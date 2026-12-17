"""Stage 7: compare Models A-E on validation and on the untouched test split.

Every model is scored with thresholds tuned on VALIDATION only, then applied unchanged to TEST.
Models whose probability files are missing are skipped (and listed), never estimated.

  A   TF-IDF, original 41-label model                       probs/tfidf_*.npy
  A0  A at the original flat 0.5 threshold (historical protocol)
  B   DistilRoBERTa, 41 labels                              probs/distilroberta_41_*.npy   (Colab)
  C   Hybrid 30/7 routing of A and B outputs                 needs A + B
  D   Specialized: TF-IDF 30-label + DistilRoBERTa 7-label    needs probs/distilroberta_7_*.npy (Colab)
  E   C + experimental rare-clause detector for 4 labels     needs A + B + rare
  E*  E without a transformer: TF-IDF on 37 labels + rare 4  (runnable on CPU; NOT Model E)

    python scripts/compare_models.py --data data --artifacts artifacts
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import prepare_dataset  # noqa: E402
from quad_hybrid.evaluate import (binarize, bootstrap_ci, contract_level, contract_max,  # noqa: E402
                                  paired_bootstrap_delta, per_category, summary)
from quad_hybrid.labels import LABELS  # noqa: E402
from quad_hybrid.models.rare import RARE_LABELS  # noqa: E402
from quad_hybrid.models.tfidf import TfidfClauseModel  # noqa: E402
from quad_hybrid.routing import DISTILROBERTA_HISTORICAL, HISTORICAL_ROUTES, RARE, TFIDF, TRANSFORMER  # noqa: E402
from quad_hybrid.thresholds import tune_thresholds  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894"]  # default validated categorical slots 1-3 (light surface)


def load(A, name):
    out = {}
    for split in ("validation", "test"):
        p = A / "probs" / f"{name}_{split}.npy"
        if p.exists():
            out[split] = np.load(p)
    return out if len(out) == 2 else None


def route(parts: dict, routes: dict) -> dict | None:
    if any(parts.get(m) is None for m in set(routes.values())):
        return None
    return {s: np.column_stack([parts[routes[l]][s][:, j] for j, l in enumerate(LABELS)]) for s in ("validation", "test")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    A = Path(args.artifacts)
    M = A / "metrics"
    F = A / "figures"
    F.mkdir(parents=True, exist_ok=True)
    ds = prepare_dataset(args.data, A / "passages.pkl")
    y = {s: ds.y(s) for s in ("validation", "test")}
    cid = {s: ds.frame(s)["contract_id"].tolist() for s in ("validation", "test")}

    tfidf, dr41, dr7, rare = load(A, "tfidf"), load(A, "distilroberta_41"), load(A, "distilroberta_7"), load(A, "rare")
    models, skipped = {"A": tfidf}, []
    models["B"] = dr41
    models["C"] = route({TFIDF: tfidf, TRANSFORMER: dr41, RARE: tfidf}, {l: (TRANSFORMER if l in DISTILROBERTA_HISTORICAL else TFIDF) for l in LABELS})
    models["D"] = route({TFIDF: tfidf, TRANSFORMER: dr7}, {l: (TRANSFORMER if l in DISTILROBERTA_HISTORICAL else TFIDF) for l in LABELS}) if dr7 else None
    models["E"] = route({TFIDF: tfidf, TRANSFORMER: dr41, RARE: rare}, HISTORICAL_ROUTES)
    models["E*"] = route({TFIDF: tfidf, RARE: rare}, {l: (RARE if l in RARE_LABELS else TFIDF) for l in LABELS})
    # D: TF-IDF half equals the masked 41-label model (see docs); transformer half needs a 7-head checkpoint
    for k in list(models):
        if models[k] is None:
            skipped.append(k)
            del models[k]

    rows, per_test, thr_by = [], {}, {}
    for name, P in models.items():
        t = np.asarray(tune_thresholds(y["validation"], np.nan_to_num(P["validation"]))["thresholds"])
        if name.startswith("E"):  # rare columns keep the CV-locked thresholds
            lock = json.loads((M / "rare_lock.json").read_text())["thresholds"]
            for l in RARE_LABELS:
                t[LABELS.index(l)] = lock[l]
        thr_by[name] = t
        for split in ("validation", "test"):
            pr = np.nan_to_num(P[split])
            s = summary(y[split], binarize(pr, t), pr)
            cs, _ = contract_level(ds.contract_labels, contract_max(pr, cid[split]), t)
            rows.append({"model": name, "split": split, **s,
                         "contract_macro_f1": cs["macro_f1"], "contract_recall_macro": cs["contract_recall_macro"],
                         "contract_recall_micro": cs["contract_recall_micro"]})
        per_test[name] = per_category(y["test"], binarize(np.nan_to_num(P["test"]), t), np.nan_to_num(P["test"]))
    # A0: historical protocol (flat 0.5)
    for split in ("validation", "test"):
        pr = tfidf[split]
        s = summary(y[split], binarize(pr, 0.5), pr)
        cs, _ = contract_level(ds.contract_labels, contract_max(pr, cid[split]), 0.5)
        rows.append({"model": "A0", "split": split, **s, "contract_macro_f1": cs["macro_f1"],
                     "contract_recall_macro": cs["contract_recall_macro"], "contract_recall_micro": cs["contract_recall_micro"]})
    per_test["A0"] = per_category(y["test"], binarize(tfidf["test"], 0.5), tfidf["test"])
    table = pd.DataFrame(rows)
    table.to_csv(M / "model_comparison.csv", index=False)
    pd.concat(per_test, axis=1).round(4).to_csv(M / "per_category_test.csv")

    # ------------------------------------------------ bootstrap on TEST (contract resampling)
    ci = {}
    for name in [m for m in ("A0", "A", "E*", "C", "D", "E", "B") if m in per_test]:
        P = tfidf["test"] if name == "A0" else np.nan_to_num(models[name]["test"])
        t = 0.5 if name == "A0" else thr_by[name]
        pred = binarize(P, t)
        ci[name] = {m: bootstrap_ci(y["test"], pred, cid["test"], m, args.n_boot) for m in ("macro_f1", "micro_f1")}
    deltas = {}
    base = binarize(tfidf["test"], thr_by["A"])
    for name in [m for m in ("E*", "C", "D", "E", "B") if m in models]:
        deltas[f"{name} - A"] = paired_bootstrap_delta(y["test"], base, binarize(np.nan_to_num(models[name]["test"]), thr_by[name]),
                                                       cid["test"], "macro_f1", args.n_boot)
    deltas["A - A0"] = paired_bootstrap_delta(y["test"], binarize(tfidf["test"], 0.5), base, cid["test"], "macro_f1", args.n_boot)

    # ------------------------------------------------ efficiency (CPU, this machine)
    tf = TfidfClauseModel.load(A / "tfidf_41.joblib")
    te = ds.frame("test")
    one = te[te["contract_id"] == te["contract_id"].iloc[0]]["chunk_text"].tolist()
    t0 = time.perf_counter()
    for _ in range(5):
        tf.predict_proba(one)
    eff = {"tfidf_ms_per_contract": round(1000 * (time.perf_counter() - t0) / 5, 1), "passages_in_sample_contract": len(one),
           "tfidf_model_mb": round(os.path.getsize(A / "tfidf_41.joblib") / 1e6, 1),
           "rare_detector_mb": round(os.path.getsize(A / "rare_detector.joblib") / 1e6, 1) if (A / "rare_detector.joblib").exists() else None,
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "transformer": json.loads((A / "distilroberta_41" / "timing.json").read_text()) if (A / "distilroberta_41" / "timing.json").exists() else "not trained here; run on Colab"}
    if "rare" in [m for m in ("rare",)] and (A / "rare_detector.joblib").exists():
        from joblib import load as jl
        from quad_hybrid.engine import RareScorer
        rs = RareScorer(jl(A / "rare_detector.joblib"))
        t0 = time.perf_counter()
        rs.predict_proba(one)
        eff["rare_ms_per_contract"] = round(1000 * (time.perf_counter() - t0), 1)

    out = {"skipped_models": skipped, "ci_test": ci, "paired_delta_test_macro_f1": deltas, "efficiency": eff,
           "test_support_zero": [l for l, s in zip(LABELS, y["test"].sum(0)) if s == 0]}
    (M / "comparison_summary.json").write_text(json.dumps(out, indent=2, default=float))
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    print(json.dumps(out, indent=2, default=lambda x: round(float(x), 4)))
    figures(per_test, ci, y, models, tfidf, thr_by, F)


def figures(per_test, ci, y, models, tfidf, thr_by, F):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False})
    # 1. per-category test F1: A0 vs A vs E*
    names = [n for n in ("A0", "A", "E*") if n in per_test]
    df = pd.DataFrame({n: per_test[n]["f1"] for n in names})
    df["support"] = per_test["A"]["support"]
    df = df[df.support > 0].sort_values("A")
    fig, ax = plt.subplots(figsize=(8, 11))
    h = 0.27
    for k, n in enumerate(names):
        ax.barh(np.arange(len(df)) + (k - 1) * h, df[n], height=h - 0.03, color=COLORS[k],
                label={"A0": "TF-IDF at 0.5", "A": "TF-IDF, tuned thresholds", "E*": "TF-IDF + rare detector"}[n])
    ax.set_yticks(np.arange(len(df)), [f"{i}  (n={int(s)})" for i, s in zip(df.index, df.support)])
    ax.set_xlabel("Test F1 (passage level, 51 contracts)")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color="#eeeeee")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Per-category test F1. n = positive test passages", loc="left", color="#191919")
    fig.tight_layout()
    fig.savefig(F / "per_category_test_f1.png", dpi=150)
    plt.close(fig)

    # 2. bootstrap CI forest plot
    fig, ax = plt.subplots(figsize=(7, 2.6))
    order = [n for n in ("A0", "A", "E*", "B", "C", "D", "E") if n in ci]
    for i, n in enumerate(order):
        p, lo, hi = ci[n]["macro_f1"]
        ax.plot([lo, hi], [i, i], color="#666666", lw=2)
        ax.plot(p, i, "o", color=COLORS[0], ms=8)
        ax.text(hi + 0.01, i, f"{p:.3f} [{lo:.3f}, {hi:.3f}]", va="center", color="#191919")
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Test macro-F1, 95% contract-bootstrap interval")
    ax.set_xlim(0.2, 0.9)
    ax.grid(axis="x", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(F / "test_macro_f1_ci.png", dpi=150)
    plt.close(fig)

    # 3. PR curves for the 4 rare categories on validation (A vs E*)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1), sharey=True)
    for ax, lab in zip(axes, RARE_LABELS):
        j = LABELS.index(lab)
        for k, (n, P) in enumerate([("A", tfidf["validation"]), ("E*", models.get("E*", {}).get("validation"))]):
            if P is None:
                continue
            pr, rc, _ = precision_recall_curve(y["validation"][:, j], np.nan_to_num(P[:, j]))
            ax.step(rc, pr, where="post", color=COLORS[k], lw=2, label={"A": "TF-IDF", "E*": "rare detector"}[n])
        ax.set_title(f"{lab}\n(validation n={int(y['validation'][:, j].sum())})", fontsize=8, loc="left")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#eeeeee")
    axes[0].set_ylabel("Precision")
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(F / "rare_pr_curves_validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
