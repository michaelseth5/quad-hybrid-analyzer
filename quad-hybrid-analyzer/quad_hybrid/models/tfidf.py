"""TF-IDF + one-vs-rest logistic regression (original Model A, retained as-is).

Configuration is unchanged from Naavya's notebook so results are comparable.
Additions: probability output, label subsetting (Model D), persistence, and
per-passage feature contributions for explanations.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from ..labels import LABELS

DEFAULT_VECTORIZER = dict(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
DEFAULT_LR = dict(class_weight="balanced", max_iter=1000)


class TfidfClauseModel:
    def __init__(self, labels: list[str] | None = None, vectorizer_kwargs=None, lr_kwargs=None, n_jobs: int = 1):
        self.labels = list(labels or LABELS)
        self.vectorizer = TfidfVectorizer(**{**DEFAULT_VECTORIZER, **(vectorizer_kwargs or {})})
        self.clf = OneVsRestClassifier(LogisticRegression(**{**DEFAULT_LR, **(lr_kwargs or {})}), n_jobs=n_jobs)

    # y must have one column per self.labels, in order
    def fit(self, texts, y: np.ndarray) -> "TfidfClauseModel":
        assert y.shape[1] == len(self.labels)
        X = self.vectorizer.fit_transform(_clean(texts))   # vocabulary from training text only
        self.clf.fit(X, y)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self.vectorizer.transform(_clean(texts)))

    # ------------------------------------------------------------- explanations
    def top_features(self, text: str, label: str, k: int = 8) -> list[tuple[str, float]]:
        """Terms that pushed this passage toward `label` (tf-idf weight x coefficient)."""
        j = self.labels.index(label)
        est = self.clf.estimators_[j]
        if not hasattr(est, "coef_"):            # constant predictor (label never seen)
            return []
        x = self.vectorizer.transform([text or ""]).tocoo()
        contrib = x.data * est.coef_[0, x.col]
        order = np.argsort(-contrib)[:k]
        vocab = self.vectorizer.get_feature_names_out()
        return [(str(vocab[x.col[i]]), float(contrib[i])) for i in order if contrib[i] > 0]

    def sentence_scores(self, sentences: list[str], label: str) -> np.ndarray:
        j = self.labels.index(label)
        X = self.vectorizer.transform(_clean(sentences))
        return self.clf.estimators_[j].predict_proba(X)[:, 1]

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "TfidfClauseModel":
        return joblib.load(path)


def _clean(texts):
    return ["" if t is None else str(t) for t in texts]
