"""Per-category threshold optimization (validation data only).

Fixes known limitation #3 (universal 0.5 threshold) without overfitting categories
that have only a handful of validation positives: categories with fewer than
`min_support` positives fall back to one shared threshold, tuned for micro-F1 across
all categories of that model.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

GRID = np.round(np.concatenate([np.arange(0.02, 0.10, 0.01), np.arange(0.10, 0.96, 0.025)]), 4)


def best_f1_threshold(y_col: np.ndarray, p_col: np.ndarray, grid=GRID) -> tuple[float, float]:
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = f1_score(y_col, (p_col >= t).astype(int), zero_division=0)
        # prefer the higher threshold on ties (fewer false positives)
        if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and t > best_t):
            best_t, best_f = float(t), float(f)
    return best_t, best_f


def global_threshold(y: np.ndarray, probs: np.ndarray, grid=GRID) -> float:
    scores = [f1_score(y, (probs >= t).astype(int), average="micro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def tune_thresholds(y: np.ndarray, probs: np.ndarray, min_support: int = 5, grid=GRID) -> dict:
    g = global_threshold(y, probs, grid)
    thr, source = np.full(y.shape[1], g), ["global"] * y.shape[1]
    for j in range(y.shape[1]):
        if y[:, j].sum() >= min_support:
            thr[j], _ = best_f1_threshold(y[:, j], probs[:, j], grid)
            source[j] = "per_category"
    return {"thresholds": thr.tolist(), "global": g, "source": source, "min_support": min_support}
