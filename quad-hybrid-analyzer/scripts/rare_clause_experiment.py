"""Stage 4: compare rare-clause detectors for the 4 unresolved categories.

Validation has only 2-6 positive passages per rare category and the test split has 1-4,
so a single split cannot rank approaches. Protocol:

  1. Grouped 5-fold CV over the 459 train+validation contracts (folds by contract).
     Every approach is refit inside each fold; out-of-fold (OOF) probabilities are pooled.
  2. Rank approaches by OOF average precision (threshold-free) and OOF F1 at the
     OOF-optimal threshold (optimistic; reported as such).
  3. Lock the chosen approach + threshold, refit on all 459 contracts, score the 51 untouched
     test contracts once.

    python scripts/rare_clause_experiment.py --data data --out artifacts
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import extract_annotations, load_contracts, multi_hot, prepare_dataset  # noqa: E402
from quad_hybrid.evaluate import per_category  # noqa: E402
from quad_hybrid.labels import LABEL_TO_ID  # noqa: E402
from quad_hybrid.models.rare import RARE_LABELS, RuleDetector, SpanRetrieval, SpecialistLR  # noqa: E402
from quad_hybrid.models.tfidf import TfidfClauseModel  # noqa: E402
from quad_hybrid.thresholds import best_f1_threshold  # noqa: E402

COLS = [LABEL_TO_ID[l] for l in RARE_LABELS]


def gold_spans(contracts, ids):
    out = {l: [] for l in RARE_LABELS}
    for c in contracts:
        if c["title"] in ids:
            for a in extract_annotations(c):
                if a["category"] in out:
                    out[a["category"]].append(a["text"])
    return out


def fit_all(frame, contracts, seed=0):
    ids = set(frame["contract_id"])
    y = multi_hot(frame["labels"])[:, COLS]
    texts = frame["chunk_text"].tolist()
    base = TfidfClauseModel(labels=RARE_LABELS).fit(texts, y)        # = original model's 4 columns
    spec = SpecialistLR(seed=seed).fit(texts, y)
    rng = np.random.default_rng(seed)
    neg = frame[frame["labels"].str.len() == 0]["chunk_text"].sample(1500, random_state=seed).tolist()
    retr = SpanRetrieval().fit(gold_spans(contracts, ids), neg)
    return {"tfidf_original": base, "specialist_lr": spec, "span_retrieval": retr, "rules": RuleDetector()}


def score_all(models, texts):
    s = {k: m.predict_proba(texts) for k, m in models.items()}
    s["rules_or_specialist"] = np.maximum(s["rules"], s["specialist_lr"])
    s["rules_or_retrieval"] = np.maximum(s["rules"], s["span_retrieval"])
    s["mean_spec_retr"] = (s["specialist_lr"] + s["span_retrieval"]) / 2
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    ds = prepare_dataset(args.data, out / "passages.pkl")
    contracts = load_contracts(args.data)
    dev = ds.passages[ds.passages["split"].isin(["train", "validation"])].reset_index(drop=True)
    y_dev = multi_hot(dev["labels"])[:, COLS]

    # ---------------------------------------------------------------- grouped CV
    oof: dict[str, np.ndarray] = {}
    for k, (tr, te) in enumerate(GroupKFold(n_splits=args.folds).split(dev, groups=dev["contract_id"])):
        models = fit_all(dev.iloc[tr], contracts, seed=k)
        scores = score_all(models, dev.iloc[te]["chunk_text"].tolist())
        for name, s in scores.items():
            oof.setdefault(name, np.zeros((len(dev), len(RARE_LABELS))))[te] = s
        print(f"fold {k + 1}/{args.folds} done", flush=True)

    rows, thresholds = [], {}
    for name, p in oof.items():
        for j, lab in enumerate(RARE_LABELS):
            t, f = best_f1_threshold(y_dev[:, j], p[:, j])
            pred = (p[:, j] >= t).astype(int)
            tp = int(((pred == 1) & (y_dev[:, j] == 1)).sum())
            # contract level: any passage above threshold
            c = pd.DataFrame({"cid": dev["contract_id"], "y": y_dev[:, j], "p": pred}).groupby("cid").max()
            ctp = int(((c.p == 1) & (c.y == 1)).sum())
            rows.append({"approach": name, "category": lab, "oof_ap": average_precision_score(y_dev[:, j], p[:, j]),
                         "oof_f1_at_best_t": f, "best_t": t, "precision": tp / max(1, pred.sum()),
                         "recall": tp / max(1, y_dev[:, j].sum()), "positives": int(y_dev[:, j].sum()),
                         "contract_recall": ctp / max(1, int(c.y.sum())), "contract_positives": int(c.y.sum())})
            thresholds[(name, lab)] = t
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "metrics" / "rare_cv_results.csv", index=False)
    table = res.pivot(index="approach", columns="category", values="oof_ap").round(3)
    table["mean_ap"] = table.mean(axis=1).round(3)
    f1t = res.pivot(index="approach", columns="category", values="oof_f1_at_best_t").round(3)
    f1t["mean_f1"] = f1t.mean(axis=1).round(3)
    print("\nOOF average precision\n", table.sort_values("mean_ap", ascending=False).to_string())
    print("\nOOF F1 at OOF-optimal threshold (optimistic)\n", f1t.sort_values("mean_f1", ascending=False).to_string())

    # ---------------------------------------------------------------- lock + test once
    best = table["mean_ap"].idxmax()
    lock = {"approach": best, "thresholds": {lab: thresholds[(best, lab)] for lab in RARE_LABELS},
            "selected_by": "mean OOF average precision, grouped 5-fold CV on train+validation"}
    final = fit_all(dev, contracts, seed=0)
    joblib.dump({"models": final, "lock": lock}, out / "rare_detector.joblib", compress=3)
    (out / "metrics" / "rare_lock.json").write_text(json.dumps(lock, indent=2))

    test = ds.frame("test")
    y_te = multi_hot(test["labels"])[:, COLS]
    s_te = score_all(final, test["chunk_text"].tolist())
    np.save(out / "probs" / "rare_test.npy", s_te[best].astype(np.float32))
    thr = np.array([lock["thresholds"][l] for l in RARE_LABELS])
    pt = per_category(y_te, (s_te[best] >= thr).astype(int), s_te[best], labels=RARE_LABELS)
    pt.round(4).to_csv(out / "metrics" / "rare_test_locked.csv")
    print(f"\nLocked approach: {best}\nTEST (51 contracts, scored once):\n", pt.round(3).to_string())


if __name__ == "__main__":
    main()
