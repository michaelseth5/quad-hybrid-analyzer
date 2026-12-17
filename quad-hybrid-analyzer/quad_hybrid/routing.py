"""Per-category model routing.

Two ways to build a routing table:

1. HISTORICAL_ROUTES - the 30 / 7 / 4 assignment from the original validation results
   (Model C). It was chosen on the same validation set it is scored on, so its validation
   numbers are optimistic by construction; only test results count.

2. `build_routes` - re-derives routes from fresh validation probabilities with
   threshold tuning and a contract-bootstrap guard: a category moves off the default
   (TF-IDF: cheaper, explainable) only if the challenger wins in >= `min_win_prob` of
   contract resamples and the category has >= `min_support` validation positives.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .evaluate import binarize, per_category, per_category_win_prob
from .labels import LABELS
from .models.rare import RARE_LABELS

TFIDF, TRANSFORMER, RARE = "tfidf", "distilroberta", "rare"

DISTILROBERTA_HISTORICAL = [
    "Affiliate License-Licensor", "Agreement Date", "Document Name", "Effective Date",
    "Expiration Date", "No-Solicit Of Customers", "Parties",
]
HISTORICAL_ROUTES: dict[str, str] = {
    lab: TRANSFORMER if lab in DISTILROBERTA_HISTORICAL else RARE if lab in RARE_LABELS else TFIDF
    for lab in LABELS
}
assert sum(v == TFIDF for v in HISTORICAL_ROUTES.values()) == 30
assert sum(v == TRANSFORMER for v in HISTORICAL_ROUTES.values()) == 7
assert sum(v == RARE for v in HISTORICAL_ROUTES.values()) == 4


def build_routes(y_val, probs: dict[str, np.ndarray], thresholds: dict[str, np.ndarray], groups,
                 default: str = TFIDF, min_win_prob: float = 0.8, min_support: int = 5,
                 rare_override: bool = True, n_boot: int = 500) -> dict:
    """Return {label: {"model", "val_f1", "win_prob", "support", "reason"}}."""
    names = list(probs)
    f1 = {m: per_category(y_val, binarize(probs[m], thresholds[m]))["f1"].to_numpy() for m in names}
    support = y_val.sum(0)
    routes = {}
    for j, lab in enumerate(LABELS):
        entry = {"model": default, "support": int(support[j]), "val_f1": {m: round(float(f1[m][j]), 4) for m in names}}
        if rare_override and lab in RARE_LABELS:
            entry.update(model=RARE, reason="unresolved category: experimental rare-clause detector")
        else:
            entry["reason"] = "default model"
        routes[lab] = entry
    for challenger in [m for m in names if m != default]:
        wp = per_category_win_prob(y_val, probs[default], probs[challenger],
                                   thresholds[default], thresholds[challenger], groups, n_boot=n_boot)
        for j, lab in enumerate(LABELS):
            r = routes[lab]
            r.setdefault("win_prob", {})[challenger] = round(float(wp[j]), 3)
            if r["model"] == RARE:
                continue
            if wp[j] >= min_win_prob and support[j] >= min_support and f1[challenger][j] > f1[default][j]:
                r.update(model=challenger, reason=f"{challenger} wins in {wp[j]:.0%} of contract resamples")
            elif f1[challenger][j] > f1[default][j]:
                r["reason"] = (f"{challenger} higher on validation but not robust "
                               f"(win prob {wp[j]:.0%}, support {int(support[j])}); kept {default}")
    return routes


def save_routes(routes: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(routes, indent=2))


def load_routes(path: str | Path) -> dict[str, str]:
    raw = json.loads(Path(path).read_text())
    return {lab: (v["model"] if isinstance(v, dict) else v) for lab, v in raw.items()}


def combine(routes: dict[str, str], probs: dict[str, np.ndarray], fallback: str = TFIDF) -> tuple[np.ndarray, dict]:
    """Build the unified (n, 41) probability matrix. If a routed model's probabilities are
    missing (e.g. no transformer checkpoint), fall back and record it."""
    n = next(iter(probs.values())).shape[0]
    out = np.zeros((n, len(LABELS)), dtype=np.float32)
    used = {}
    for j, lab in enumerate(LABELS):
        m = routes[lab]
        if m not in probs or np.isnan(probs[m][:, j]).all():
            m = fallback
        out[:, j] = probs[m][:, j]
        used[lab] = m
    return out, used
