"""Metrics: passage-level, contract-level, PR/AP, and contract-level bootstrap CIs.

Conventions (stated so numbers are comparable):
- Macro-F1 averages over categories WITH at least one gold positive in the evaluated
  split ("macro_f1"). `macro_f1_all41` also reports sklearn's convention, where a
  category with no positives and no predictions scores 0. The historical team numbers
  used sklearn's average="macro" over all 41 on validation, where every category had
  positives, so the two coincide there.
- Contract-level metrics treat a contract as positive for a label if any passage is.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from .labels import LABELS


def binarize(probs: np.ndarray, thresholds) -> np.ndarray:
    t = np.broadcast_to(np.asarray(thresholds, dtype=float), (probs.shape[1],))
    return (probs >= t).astype(np.int8)


def per_category(y: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None, labels=LABELS) -> pd.DataFrame:
    tp = ((y == 1) & (pred == 1)).sum(0)
    fp = ((y == 0) & (pred == 1)).sum(0)
    fn = ((y == 1) & (pred == 0)).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    labels = list(labels)
    if len(labels) != y.shape[1]:
        raise ValueError(f"{len(labels)} label names for {y.shape[1]} columns")
    df = pd.DataFrame({"support": y.sum(0), "tp": tp, "fp": fp, "fn": fn,
                       "precision": prec, "recall": rec, "f1": f1}, index=list(labels))
    if probs is not None:
        df["avg_precision"] = [average_precision_score(y[:, j], probs[:, j]) if y[:, j].any() else np.nan
                               for j in range(y.shape[1])]
    return df


def summary(y: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None) -> dict:
    has_pos = y.sum(0) > 0
    out = {
        "macro_f1": f1_score(y[:, has_pos], pred[:, has_pos], average="macro", zero_division=0),
        "macro_f1_all41": f1_score(y, pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "categories_evaluated": int(has_pos.sum()),
        "zero_f1_categories": int((per_category(y, pred, labels=range(y.shape[1]))["f1"].to_numpy()[has_pos] == 0).sum()),
        "false_positives": int(((y == 0) & (pred == 1)).sum()),
        "false_negatives": int(((y == 1) & (pred == 0)).sum()),
    }
    if probs is not None:
        aps = [average_precision_score(y[:, j], probs[:, j]) for j in np.flatnonzero(has_pos)]
        out["mean_avg_precision"] = float(np.mean(aps))
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def pr_curve(y_col: np.ndarray, p_col: np.ndarray):
    return precision_recall_curve(y_col, p_col)


# ------------------------------------------------------------------- contract level
def contract_max(probs: np.ndarray, contract_ids) -> pd.DataFrame:
    """Aggregate passage probabilities to contracts with max-pooling."""
    df = pd.DataFrame(probs, columns=LABELS)
    df["contract_id"] = list(contract_ids)
    return df.groupby("contract_id", sort=False).max()


def contract_level(y_contract: pd.DataFrame, p_contract: pd.DataFrame, thresholds) -> tuple[dict, pd.DataFrame]:
    y = y_contract.loc[p_contract.index].to_numpy()
    p = p_contract.to_numpy()
    pred = binarize(p, thresholds)
    per = per_category(y, pred, p, labels=list(p_contract.columns))
    s = summary(y, pred, p)
    has = y.sum(0) > 0
    s["contract_recall_macro"] = round(float(per["recall"][has].mean()), 4)
    s["contract_recall_micro"] = round(float(per["tp"].sum() / max(1, per["tp"].sum() + per["fn"].sum())), 4)
    return s, per


# ------------------------------------------------------------------- bootstrap
def bootstrap_ci(y: np.ndarray, pred: np.ndarray, groups, metric: str = "macro_f1",
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Contract-level (cluster) bootstrap: resample contracts, keep all their passages."""
    groups = np.asarray(list(groups))
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([idx_by[g] for g in pick])
        vals.append(summary(y[ix], pred[ix])[metric])
    point = summary(y, pred)[metric]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def paired_bootstrap_delta(y, pred_a, pred_b, groups, metric="macro_f1", n_boot=1000, seed=0):
    """Distribution of metric(B) - metric(A) under contract resampling. Returns (delta, lo, hi, P(B>A))."""
    groups = np.asarray(list(groups))
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([idx_by[g] for g in pick])
        d.append(summary(y[ix], pred_b[ix])[metric] - summary(y[ix], pred_a[ix])[metric])
    d = np.asarray(d)
    delta = summary(y, pred_b)[metric] - summary(y, pred_a)[metric]
    return float(delta), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float((d > 0).mean())


def per_category_win_prob(y, probs_a, probs_b, thr_a, thr_b, groups, n_boot=500, seed=0) -> np.ndarray:
    """For each category, P(F1_B > F1_A) under contract resampling (ties count half)."""
    groups = np.asarray(list(groups))
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    pa, pb = binarize(probs_a, thr_a), binarize(probs_b, thr_b)
    rng = np.random.default_rng(seed)
    wins = np.zeros(y.shape[1])
    for _ in range(n_boot):
        ix = np.concatenate([idx_by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        fa = per_category(y[ix], pa[ix])["f1"].to_numpy()
        fb = per_category(y[ix], pb[ix])["f1"].to_numpy()
        wins += (fb > fa) + 0.5 * (fb == fa)
    return wins / n_boot
