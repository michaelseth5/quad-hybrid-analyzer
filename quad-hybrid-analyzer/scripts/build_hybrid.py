"""Stage 5: lock the hybrid's routing, thresholds and reliability using VALIDATION data only.

    python scripts/build_hybrid.py --routing historical     # Model C/E routing (30/7/4)
    python scripts/build_hybrid.py --routing rebuilt        # re-derive routes (needs transformer probs)

Inputs (whatever exists):
  artifacts/probs/tfidf_validation.npy                  (required)
  artifacts/probs/distilroberta_41_validation.npy       (optional, from Colab)
  artifacts/rare_detector.joblib + metrics/rare_*       (optional, from rare_clause_experiment.py)
Outputs:
  artifacts/hybrid/{routing,thresholds,reliability}.json
  artifacts/probs/rare_{validation,test}.npy            (41-wide, NaN outside rare columns)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import load_contracts, prepare_dataset  # noqa: E402
from quad_hybrid.engine import RareScorer  # noqa: E402
from quad_hybrid.evaluate import binarize, contract_level, contract_max, per_category  # noqa: E402
from quad_hybrid.labels import LABELS  # noqa: E402
from quad_hybrid.models.rare import RARE_LABELS  # noqa: E402
from quad_hybrid.routing import HISTORICAL_ROUTES, RARE, TFIDF, TRANSFORMER, build_routes, save_routes  # noqa: E402
from quad_hybrid.thresholds import tune_thresholds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rare_clause_experiment import fit_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--routing", default="historical", choices=["historical", "rebuilt"])
    ap.add_argument("--min-support", type=int, default=5)
    args = ap.parse_args()
    A = Path(args.artifacts)
    ds = prepare_dataset(args.data, A / "passages.pkl")
    va, te = ds.frame("validation"), ds.frame("test")
    yv = ds.y("validation")

    probs = {TFIDF: np.load(A / "probs" / "tfidf_validation.npy")}
    tr_path = A / "probs" / "distilroberta_41_validation.npy"
    if tr_path.exists():
        probs[TRANSFORMER] = np.load(tr_path)
    thresholds = {m: np.asarray(tune_thresholds(yv, p, args.min_support)["thresholds"]) for m, p in probs.items()}

    # rare detector: validation probs from a TRAIN-ONLY refit (the saved detector saw validation)
    lock = None
    if (A / "rare_detector.joblib").exists():
        bundle = joblib.load(A / "rare_detector.joblib")
        lock = bundle["lock"]
        if not (A / "probs" / "rare_validation.npy").exists():
            train_only = RareScorer({"models": fit_all(ds.frame("train"), load_contracts(args.data)), "lock": lock})
            np.save(A / "probs" / "rare_validation.npy", train_only.predict_proba(va["chunk_text"].tolist()))
        np.save(A / "probs" / "rare_test.npy", RareScorer(bundle).predict_proba(te["chunk_text"].tolist()))
        probs[RARE] = np.load(A / "probs" / "rare_validation.npy")
        t = np.full(len(LABELS), np.nan)
        for lab in RARE_LABELS:
            t[LABELS.index(lab)] = lock["thresholds"][lab]
        thresholds[RARE] = t

    if args.routing == "historical":
        routes = {lab: {"model": m, "reason": "historical validation winner (30/7/4)"} for lab, m in HISTORICAL_ROUTES.items()}
    else:
        assert TRANSFORMER in probs, "rebuilt routing needs transformer validation probabilities"
        two = {k: probs[k] for k in (TFIDF, TRANSFORMER)}
        routes = build_routes(yv, two, {k: thresholds[k] for k in two}, va["contract_id"])
    if RARE not in probs:
        for lab in RARE_LABELS:
            routes[lab]["note"] = "rare detector not built; falls back to TF-IDF"

    # unified thresholds + reliability for the model each category will actually use
    final_thr, reliability = {}, {}
    rare_cv = pd.read_csv(A / "metrics" / "rare_cv_results.csv") if (A / "metrics" / "rare_cv_results.csv").exists() else None
    cmax = {m: contract_max(np.nan_to_num(p), va["contract_id"]) for m, p in probs.items()}
    for j, lab in enumerate(LABELS):
        m = routes[lab]["model"] if routes[lab]["model"] in probs else TFIDF
        thr = float(thresholds[m][j])
        final_thr[lab] = round(thr, 4)
        pc = per_category(yv[:, [j]], binarize(np.nan_to_num(probs[m][:, [j]]), thr), labels=[lab]).iloc[0]
        _, cper = contract_level(ds.contract_labels[[lab]], cmax[m][[lab]], thr)
        rec = {"model_used": m, "val_support": int(pc.support), "val_f1": round(float(pc.f1), 3),
               "val_precision": round(float(pc.precision), 3), "val_recall": round(float(pc.recall), 3),
               "contract_recall": round(float(cper["recall"].iloc[0]), 3),
               "contract_support": int(cper["support"].iloc[0])}
        if m == RARE and rare_cv is not None:
            row = rare_cv[(rare_cv.approach == lock["approach"]) & (rare_cv.category == lab)].iloc[0]
            rec.update(cv_f1=round(float(row.oof_f1_at_best_t), 3), cv_contract_recall=round(float(row.contract_recall), 3),
                       contract_recall=round(float(row.contract_recall), 3), basis="grouped 5-fold CV, train+validation")
        f1 = rec.get("cv_f1", rec["val_f1"])
        rec["tier"] = ("experimental" if lab in RARE_LABELS or f1 < 0.3
                       else "reliable" if f1 >= 0.5 and rec["val_support"] >= 10 else "limited")
        reliability[lab] = rec

    H = A / "hybrid"
    save_routes(routes, H / "routing.json")
    (H / "thresholds.json").write_text(json.dumps(final_thr, indent=2))
    (H / "reliability.json").write_text(json.dumps(reliability, indent=2))
    tiers = pd.Series({k: v["tier"] for k, v in reliability.items()}).value_counts().to_dict()
    used = pd.Series({k: v["model_used"] for k, v in reliability.items()}).value_counts().to_dict()
    print(json.dumps({"routing": args.routing, "models_available": list(probs), "categories_by_model_used": used,
                      "tiers": tiers}, indent=2))


if __name__ == "__main__":
    main()
