"""Unified 41-category inference engine (QUAD Hybrid Analyzer).

contract text -> 512-token overlapping passages -> routed models -> unified 41-prob matrix
-> per-category thresholds -> contract-level max pooling -> status per category
-> evidence (passage + best sentence + TF-IDF terms) -> risk v2 -> structured report

Status per category (fixes "uncertain reported as absent"):
  present                  p >= threshold, detector reliable enough to assert
  possible                 p >= threshold * review_band, or p >= threshold on an experimental detector
  not_detected             p below band and the detector's contract-level recall is high
  not_detected_unreliable  p below band but the detector often misses this category
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .data import create_chunks
from .labels import LABELS
from .models.rare import RARE_LABELS, RuleDetector, split_sentences
from .models.tfidf import TfidfClauseModel
from .risk import infer_contract_type, score_contract
from .routing import RARE, TFIDF, TRANSFORMER, combine

DISCLAIMER = ("Automated triage to support human review. Not legal advice. Predictions can be wrong; "
              "'possible' and 'unreliable' items need manual confirmation.")


class RareScorer:
    """Wraps the locked rare-clause approach; returns 41-wide probabilities (NaN elsewhere)."""

    def __init__(self, bundle: dict):
        self.models, self.lock = bundle["models"], bundle["lock"]

    def predict_proba(self, texts) -> np.ndarray:
        name = self.lock["approach"]
        need = {"rules_or_specialist": ("rules", "specialist_lr"), "rules_or_retrieval": ("rules", "span_retrieval"),
                "mean_spec_retr": ("specialist_lr", "span_retrieval")}.get(name, (name,))
        parts = {k: self.models[k].predict_proba(texts) for k in need}
        if name == "rules_or_specialist":
            p = np.maximum(parts["rules"], parts["specialist_lr"])
        elif name == "rules_or_retrieval":
            p = np.maximum(parts["rules"], parts["span_retrieval"])
        elif name == "mean_spec_retr":
            p = (parts["specialist_lr"] + parts["span_retrieval"]) / 2
        else:
            p = parts[name]
        out = np.full((len(texts), len(LABELS)), np.nan, dtype=np.float32)
        for j, lab in enumerate(RARE_LABELS):
            out[:, LABELS.index(lab)] = p[:, j]
        return out


class HybridAnalyzer:
    def __init__(self, tfidf: TfidfClauseModel, routes: dict, thresholds: dict, reliability: dict,
                 transformer=None, rare: RareScorer | None = None, review_band: float = 0.5,
                 min_absence_recall: float = 0.8):
        self.tfidf, self.transformer, self.rare = tfidf, transformer, rare
        self.routes, self.thresholds, self.reliability = routes, thresholds, reliability
        self.review_band, self.min_absence_recall = review_band, min_absence_recall
        self.rules = RuleDetector()

    @classmethod
    def from_dir(cls, artifacts: str | Path, load_transformer: bool = True) -> "HybridAnalyzer":
        a = Path(artifacts)
        h = a / "hybrid"
        routes = {k: v["model"] for k, v in json.loads((h / "routing.json").read_text()).items()}
        thresholds = json.loads((h / "thresholds.json").read_text())
        reliability = json.loads((h / "reliability.json").read_text())
        transformer = None
        ckpt = a / "distilroberta_41"
        if load_transformer and ckpt.exists():
            from .models.transformer import TransformerClauseModel

            transformer = TransformerClauseModel.load(ckpt)
        rare = RareScorer(joblib.load(a / "rare_detector.joblib")) if (a / "rare_detector.joblib").exists() else None
        return cls(TfidfClauseModel.load(a / "tfidf_41.joblib"), routes, thresholds, reliability, transformer, rare)

    # ------------------------------------------------------------------ passage probabilities
    def passage_probs(self, texts: list[str]) -> tuple[np.ndarray, dict]:
        probs = {TFIDF: self.tfidf.predict_proba(texts)}
        if self.transformer is not None:
            p = np.full((len(texts), len(LABELS)), np.nan, dtype=np.float32)
            tp = self.transformer.predict_proba(texts)
            for j, lab in enumerate(self.transformer.cfg.labels):
                p[:, LABELS.index(lab)] = tp[:, j]
            probs[TRANSFORMER] = p
        if self.rare is not None:
            probs[RARE] = self.rare.predict_proba(texts)
        unified, used = combine(self.routes, probs)
        return unified, used

    # ------------------------------------------------------------------ status
    def _status(self, lab: str, p: float, used: str) -> str:
        thr = self.thresholds[lab]
        rel = self.reliability.get(lab, {})
        experimental = rel.get("tier") == "experimental" or used != self.routes[lab]
        if p >= thr:
            return "possible" if experimental else "present"
        if p >= thr * self.review_band:
            return "possible"
        if rel.get("contract_recall", 0.0) >= self.min_absence_recall and not experimental:
            return "not_detected"
        return "not_detected_unreliable"

    # ------------------------------------------------------------------ evidence
    def _evidence(self, lab: str, passage: dict, k_terms: int = 6) -> dict:
        text = passage["chunk_text"]
        sents = split_sentences(text)
        best = None
        if lab in RARE_LABELS:
            hits = self.rules.match(text, lab)
            if hits:
                s, e, pat = hits[0]
                best = (s, e, "rule match")
        if best is None:
            scores = self.tfidf.sentence_scores([s for _, _, s in sents], lab)
            i = int(np.argmax(scores))
            best = (sents[i][0], sents[i][1], f"highest-scoring sentence (tf-idf {scores[i]:.2f})")
        s, e, how = best
        return {"passage_index": int(passage["chunk_id"]),
                "char_start": int(passage["chunk_start"] + s), "char_end": int(passage["chunk_start"] + e),
                "sentence": text[s:e].strip()[:1200], "selection": how,
                "top_terms": [t for t, _ in self.tfidf.top_features(text, lab, k_terms)]}

    # ------------------------------------------------------------------ main entry
    def analyze(self, text: str, title: str | None = None, top_passages: int = 2) -> dict:
        chunks = create_chunks(text)
        if not chunks:
            raise ValueError("empty contract text")
        texts = [c["chunk_text"] for c in chunks]
        P, used = self.passage_probs(texts)
        clauses, risk_input = {}, {}
        for j, lab in enumerate(LABELS):
            order = np.argsort(-P[:, j])
            pmax = float(P[order[0], j])
            status = self._status(lab, pmax, used[lab])
            entry = {"status": status, "probability": round(pmax, 4), "threshold": self.thresholds[lab],
                     "model": used[lab], "routed_model": self.routes[lab],
                     "reliability": self.reliability.get(lab, {}), "evidence": []}
            if status in ("present", "possible"):
                entry["evidence"] = [self._evidence(lab, chunks[i]) for i in order[:top_passages]
                                     if P[i, j] >= self.thresholds[lab] * self.review_band]
            clauses[lab] = entry
            risk_input[lab] = {"status": status,
                               "text": entry["evidence"][0]["sentence"] if entry["evidence"] else None}
        doc_name = clauses["Document Name"]["evidence"][0]["sentence"] if clauses["Document Name"]["evidence"] else ""
        ctype = infer_contract_type(" ".join(x for x in (title, doc_name) if x))
        risk = score_contract(risk_input, ctype)
        return {
            "title": title,
            "contract_type": ctype,
            "n_passages": len(chunks),
            "risk": {"score": risk.score, "level": risk.level,
                     "drivers": [{"category": r.category, "score": r.score, "level": r.level, "status": r.status,
                                  "reasons": r.reasons} for r in risk.drivers],
                     "review_flags": risk.review_flags},
            "summary": {s: sorted(l for l, v in clauses.items() if v["status"] == s)
                        for s in ("present", "possible", "not_detected", "not_detected_unreliable")},
            "clauses": clauses,
            "models_used": sorted(set(used.values())),
            "fallbacks": {l: f"{self.routes[l]} unavailable, used {m}" for l, m in used.items() if m != self.routes[l]},
            "disclaimer": DISCLAIMER,
        }
