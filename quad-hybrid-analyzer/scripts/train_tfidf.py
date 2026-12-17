"""Stage 2: train the original TF-IDF model (Model A) and save passage probabilities.

    python scripts/train_tfidf.py --data data --out artifacts

Writes:
  artifacts/tfidf_41.joblib                  trained model
  artifacts/probs/tfidf_{validation,test}.npy passage probabilities (41 columns, LABELS order)
  artifacts/metrics/tfidf_validation_t05.csv  per-category validation metrics at 0.5
  artifacts/metrics/tfidf_timing.json         fit / inference time, model size
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import prepare_dataset  # noqa: E402
from quad_hybrid.evaluate import binarize, per_category, summary  # noqa: E402
from quad_hybrid.models.tfidf import TfidfClauseModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "probs").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    ds = prepare_dataset(args.data, out / "passages.pkl")
    tr = ds.frame("train")
    t0 = time.perf_counter()
    model = TfidfClauseModel(n_jobs=args.n_jobs).fit(tr["chunk_text"], ds.y("train"))
    fit_s = time.perf_counter() - t0
    model.save(out / "tfidf_41.joblib")

    timing = {"fit_seconds": round(fit_s, 1), "model_bytes": os.path.getsize(out / "tfidf_41.joblib")}
    for split in ("validation", "test"):
        fr = ds.frame(split)
        t0 = time.perf_counter()
        p = model.predict_proba(fr["chunk_text"])
        timing[f"{split}_ms_per_passage"] = round(1000 * (time.perf_counter() - t0) / len(fr), 3)
        np.save(out / "probs" / f"tfidf_{split}.npy", p.astype(np.float32))

    yv, pv = ds.y("validation"), np.load(out / "probs" / "tfidf_validation.npy")
    per_category(yv, binarize(pv, 0.5), pv).to_csv(out / "metrics" / "tfidf_validation_t05.csv")
    s = summary(yv, binarize(pv, 0.5), pv)
    (out / "metrics" / "tfidf_timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps({"validation@0.5": s, **timing}, indent=2))


if __name__ == "__main__":
    main()
