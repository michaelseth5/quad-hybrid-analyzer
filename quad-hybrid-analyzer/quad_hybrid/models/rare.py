"""Experimental detectors for the four categories both historical models scored 0 on:

  Most Favored Nation, Price Restrictions, Third Party Beneficiary,
  Unlimited/All-You-Can-Eat-License

Approaches implemented (all CPU-only, trainable in seconds):
  1. RuleDetector        - targeted regular expressions written from TRAINING-split spans only
  2. SpanRetrieval       - nearest-neighbour retrieval: each passage sentence vs. gold training
                           spans, TF-IDF (word + char) cosine; score = best similarity
  3. SpecialistLR        - one binary TF-IDF LR per category with positive oversampling and
                           word+char n-grams
  4. EmbeddingRetrieval  - same as (2) with any sentence encoder (e.g. sentence-transformers,
                           Legal-BERT mean pooling). Needs model download, so it is provided
                           for Colab and NOT run in the reference results.
Approaches like focal loss / Legal-BERT / DeBERTa fine-tuning live in models/transformer.py.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

RARE_LABELS = [
    "Most Favored Nation",
    "Price Restrictions",
    "Third Party Beneficiary",
    "Unlimited/All-You-Can-Eat-License",
]

_SENT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\"])|\n\s*\n")


def split_sentences(text: str, min_chars: int = 25) -> list[tuple[int, int, str]]:
    """Rough legal sentence splitter returning (start, end, text) character spans."""
    out, pos = [], 0
    for m in list(_SENT.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        seg = text[pos:end]
        if len(seg.strip()) >= min_chars:
            lead = len(seg) - len(seg.lstrip())
            out.append((pos + lead, end, seg.strip()))
        pos = m.end() if m else len(text)
    return out or [(0, len(text), text)]


# --------------------------------------------------------------------------- 1. rules
_I = re.I | re.S
RULES: dict[str, dict[str, list[str]]] = {
    "Most Favored Nation": {
        "positive": [
            r"most[- ]favou?red",
            r"\bMFN\b",
            r"no less favou?rable than",
            r"(?:terms|prices?|rates?|treatment|conditions)[^.]{0,60}more favou?rable than",
            r"more favou?rable (?:terms|prices?|rates?|treatment|conditions)",
            r"lowest (?:net )?(?:price|rate|fee)s?[^.]{0,80}(?:any|other) (?:third part|customer|licensee|distributor|person)",
            r"(?:benefit|advantage) of any (?:and all )?(?:lower|better) (?:price|terms)",
            r"(?:best|lowest) (?:price|terms)[^.]{0,40}(?:offered|granted|provided) to any",
        ],
        "negative": [],
    },
    "Third Party Beneficiary": {
        "positive": [
            r"(?:is|are|be|been|deemed(?: to be)?|constitutes?|as) (?:an? )?(?:direct |express(?:ly)? |intended |specific |the )*third[- ]party (?:creditor )?beneficiar",
            r"intended (?:third[- ]party )?beneficiar(?:y|ies) (?:of|to|hereof|hereunder)",
            r"except (?:as|that|for)[^.]{0,120}third[- ]party beneficiar",
            r"third[- ]party beneficiar[^.]{0,60}(?:right|entitled) to enforce",
        ],
        # generic boilerplate disclaimers ("no third-party beneficiaries") are not positives in CUAD
        "negative": [
            r"\bno (?:person|entity|one|other person)?[^.]{0,20}third[- ]party beneficiar",
            r"(?:not|nor)\b[^.]{0,60}third[- ]party beneficiar",
        ],
    },
    "Price Restrictions": {
        "positive": [
            r"(?:prices?|fees?|rates?)[^.]{0,80}(?:shall|may|will) not (?:be )?(?:increased?|exceed|change|raised?)",
            r"(?:shall|may|will) not (?:increase|raise|change)[^.]{0,40}(?:the )?(?:prices?|fees?|rates?)",
            r"(?:increase|adjust)\w*[^.]{0,80}(?:prices?|fees?|rates?)[^.]{0,80}(?:CPI|consumer price index|\d+(?:\.\d+)?\s?%|percent)",
            r"(?:prices?|fees?)[^.]{0,60}(?:adjusted|changed) (?:only|annually)",
            r"(?:prices?|fees?|rates?)[^.]{0,40}(?:fixed|firm) (?:for|during)",
            r"notice of any (?:price|rate|fee) (?:change|increase)",
        ],
        "negative": [],
    },
    "Unlimited/All-You-Can-Eat-License": {
        "positive": [
            r"unlimited (?:number of|runs|copies|users|use|access|seats|installations|licen[cs]es)",
            r"for an unlimited number",
            r"all[- ]you[- ]can[- ]eat",
            r"enterprise[- ]wide (?:licen[cs]e|right|use)",
            r"without (?:any )?limit(?:ation)? (?:on|as to|to) the number of",
            r"(?:grants?|granted)[^.]{0,120}\bunlimited\b",
        ],
        "negative": [],
    },
}
_COMPILED = {k: {kind: [re.compile(p, _I) for p in ps] for kind, ps in v.items()} for k, v in RULES.items()}


class RuleDetector:
    labels = RARE_LABELS

    def match(self, text: str, label: str) -> list[tuple[int, int, str]]:
        """Positive matches not overlapping a negative (disclaimer) match in the same sentence."""
        hits = []
        for s, e, sent in split_sentences(text or ""):
            if any(n.search(sent) for n in _COMPILED[label]["negative"]) and not re.search(r"\bexcept\b", sent, re.I):
                continue
            for p in _COMPILED[label]["positive"]:
                m = p.search(sent)
                if m:
                    hits.append((s, e, p.pattern))
                    break
        return hits

    def predict_proba(self, texts) -> np.ndarray:
        """1.0 if any rule fires, else 0.0 (rules are binary; column order = RARE_LABELS)."""
        return np.array([[float(bool(self.match(t, lab))) for lab in self.labels] for t in texts])


# --------------------------------------------------------------------------- 2. span retrieval
class SpanRetrieval:
    """kNN against gold training spans. Fit on spans (positives) plus a sample of negative sentences
    so the vectorizer's idf reflects ordinary contract language."""

    def __init__(self, labels=RARE_LABELS):
        self.labels = list(labels)
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)

    def _vec(self, texts):
        from sklearn.preprocessing import normalize
        return normalize(hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr())

    def fit(self, spans_by_label: dict[str, list[str]], background: list[str]) -> "SpanRetrieval":
        corpus = [s for lab in self.labels for s in spans_by_label.get(lab, [])] + list(background)
        self.word.fit(corpus)
        self.char.fit(corpus)
        self.protos = {lab: self._vec(spans_by_label.get(lab, []) or [""]) for lab in self.labels}
        return self

    def score_sentences(self, sentences: list[str], label: str) -> np.ndarray:
        if not sentences:
            return np.zeros(0)
        sim = self._vec(sentences) @ self.protos[label].T
        return np.asarray(sim.max(axis=1).todense()).ravel()

    def predict_proba(self, texts) -> np.ndarray:
        out = np.zeros((len(texts), len(self.labels)))
        for i, t in enumerate(texts):
            sents = [s for _, _, s in split_sentences(t or "")]
            for j, lab in enumerate(self.labels):
                sc = self.score_sentences(sents, lab)
                out[i, j] = float(sc.max()) if len(sc) else 0.0
        return out


# --------------------------------------------------------------------------- 3. specialist LR
class SpecialistLR:
    def __init__(self, labels=RARE_LABELS, oversample: int = 10, C: float = 4.0, seed: int = 0):
        self.labels, self.oversample, self.C, self.seed = list(labels), oversample, C, seed
        self.word = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=80000, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=3, max_features=80000,
                                    sublinear_tf=True)

    def _X(self, texts):
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, texts, y: np.ndarray) -> "SpecialistLR":
        texts = list(texts)
        self.word.fit(texts)
        self.char.fit(texts)
        X = self._X(texts)
        self.models = []
        for j in range(len(self.labels)):
            pos = np.flatnonzero(y[:, j] == 1)
            idx = np.concatenate([np.arange(len(texts))] + [pos] * (self.oversample - 1))
            m = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")
            m.fit(X[idx], y[idx, j])
            self.models.append(m)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        X = self._X(list(texts))
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])


# --------------------------------------------------------------------------- 4. embeddings (Colab)
class EmbeddingRetrieval:
    """Same as SpanRetrieval but with a dense encoder.

    encode: callable(list[str]) -> np.ndarray of L2-normalised embeddings. Example (Colab):
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        enc = lambda xs: st.encode(xs, normalize_embeddings=True, batch_size=64)
    """

    def __init__(self, encode, labels=RARE_LABELS):
        self.encode, self.labels = encode, list(labels)

    def fit(self, spans_by_label: dict[str, list[str]]) -> "EmbeddingRetrieval":
        self.protos = {lab: self.encode(spans_by_label[lab]) for lab in self.labels}
        return self

    def predict_proba(self, texts) -> np.ndarray:
        out = np.zeros((len(texts), len(self.labels)))
        for i, t in enumerate(texts):
            sents = [s for _, _, s in split_sentences(t or "")]
            E = self.encode(sents)
            for j, lab in enumerate(self.labels):
                out[i, j] = float((E @ self.protos[lab].T).max())
        return out
