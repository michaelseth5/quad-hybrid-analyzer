"""Stage 3: train DistilRoBERTa (or Legal-BERT / DeBERTa) on the team split. Run on a GPU (Colab T4).

Model B  (41 labels):   python scripts/train_transformer.py --out artifacts/distilroberta_41
Model D  (7 labels):    python scripts/train_transformer.py --labels historical7 --out artifacts/distilroberta_7
Rare (focal, 4 labels): python scripts/train_transformer.py --labels rare4 --loss focal --out artifacts/distilroberta_rare4

Writes the checkpoint (+ thresholds.json, model_info.json) and passage probabilities
artifacts/probs/<name>_{validation,test}.npy expanded to 41 columns (NaN where not modelled).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import multi_hot, prepare_dataset  # noqa: E402
from quad_hybrid.labels import LABEL_TO_ID, LABELS  # noqa: E402
from quad_hybrid.models.rare import RARE_LABELS  # noqa: E402
from quad_hybrid.models.transformer import TrainConfig, TransformerClauseModel, expand_to_41  # noqa: E402
from quad_hybrid.routing import DISTILROBERTA_HISTORICAL  # noqa: E402

LABEL_SETS = {"all41": LABELS, "historical7": DISTILROBERTA_HISTORICAL, "rare4": RARE_LABELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="all41", choices=list(LABEL_SETS))
    ap.add_argument("--model-name", default="distilbert/distilroberta-base")
    ap.add_argument("--loss", default="weighted_bce", choices=["bce", "weighted_bce", "focal"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    labels = list(LABEL_SETS[args.labels])
    cols = [LABEL_TO_ID[l] for l in labels]
    ds = prepare_dataset(args.data, Path(args.artifacts) / "passages.pkl")
    tr, va, te = ds.frame("train"), ds.frame("validation"), ds.frame("test")
    ytr, yva = multi_hot(tr["labels"])[:, cols], multi_hot(va["labels"])[:, cols]

    cfg = TrainConfig(model_name=args.model_name, labels=labels, loss=args.loss, epochs=args.epochs,
                      batch_size=args.batch_size, lr=args.lr, max_length=args.max_length, seed=args.seed)
    model = TransformerClauseModel(cfg)
    model.fit(tr["chunk_text"].tolist(), ytr, va["chunk_text"].tolist(), yva, out_dir=args.out)

    name = Path(args.out).name
    probs_dir = Path(args.artifacts) / "probs"
    probs_dir.mkdir(parents=True, exist_ok=True)
    timing = {}
    for split, fr in (("validation", va), ("test", te)):
        t0 = time.perf_counter()
        p = model.predict_proba(fr["chunk_text"].tolist())
        timing[f"{split}_ms_per_passage"] = round(1000 * (time.perf_counter() - t0) / len(fr), 2)
        np.save(probs_dir / f"{name}_{split}.npy", expand_to_41(p, labels))
    n_params = sum(p.numel() for p in model.model.parameters())
    timing.update(params=n_params, device=str(model.device))
    (Path(args.out) / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
