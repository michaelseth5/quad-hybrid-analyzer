"""DistilRoBERTa multi-label clause classifier (Model B, retrained) and specialized heads (Model D).

Fixes vs. the original experiments:
  - 512-token inputs in BOTH training and inference (limitation #4: the end-to-end pipeline
    used 256-token windows against a 512-token checkpoint)
  - linear warmup/decay schedule, more epochs, early stopping on validation macro-F1
    measured AFTER per-category threshold tuning (limitations #1, #3)
  - selectable loss: bce | weighted_bce (pos_weight = sqrt(neg/pos), the team's formula) |
    focal (gamma=2, alpha from frequency) for rare classes
  - optional label subset, e.g. the 7 historically transformer-routed labels (Model D)
  - every checkpoint saves thresholds.json and model_info.json next to the weights
Sigmoid per label (independent outputs). Softmax is never used: passages are multi-label.

Runs on a Colab T4 (fp16 autocast). Not executed in the reference CPU environment except
for a tiny random-weight smoke test (tests/test_transformer_smoke.py).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..evaluate import binarize, summary
from ..labels import LABELS
from ..thresholds import tune_thresholds


@dataclass
class TrainConfig:
    model_name: str = "distilbert/distilroberta-base"   # also: nlpaueb/legal-bert-base-uncased, microsoft/deberta-v3-base
    labels: list[str] = field(default_factory=lambda: list(LABELS))
    max_length: int = 512
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    epochs: int = 6
    patience: int = 2
    loss: str = "weighted_bce"          # bce | weighted_bce | focal
    focal_gamma: float = 2.0
    pos_weight_cap: float = 50.0
    min_support_threshold: int = 5
    seed: int = 42
    fp16: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pos_weight_sqrt(y: np.ndarray, cap: float = 50.0) -> torch.Tensor:
    pos = y.sum(0)
    neg = len(y) - pos
    return torch.tensor(np.clip(np.sqrt(neg / np.clip(pos, 1, None)), 1.0, cap), dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = targets * p + (1 - targets) * (1 - p)
        a = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        return (a * (1 - pt) ** self.gamma * bce).mean()


class PassageDataset(Dataset):
    def __init__(self, texts, y=None):
        self.texts = ["" if t is None else str(t) for t in texts]
        self.y = None if y is None else np.asarray(y, dtype=np.float32)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], (None if self.y is None else self.y[i])


def _collate(tokenizer, max_length):
    def fn(rows):
        texts, ys = zip(*rows)
        enc = tokenizer(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        if ys[0] is not None:
            enc["labels"] = torch.tensor(np.stack(ys), dtype=torch.float32)
        return enc
    return fn


class TransformerClauseModel:
    def __init__(self, cfg: TrainConfig, model=None, tokenizer=None, device=None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
        self.model = model or AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name, num_labels=len(cfg.labels), problem_type="multi_label_classification")
        self.model.to(self.device)
        self.thresholds = np.full(len(cfg.labels), 0.5)
        self.history: list[dict] = []

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 32) -> np.ndarray:
        self.model.eval()
        dl = DataLoader(PassageDataset(texts), batch_size=batch_size,
                        collate_fn=_collate(self.tokenizer, self.cfg.max_length))
        out = []
        use_amp = self.cfg.fp16 and self.device.type == "cuda"
        for batch in dl:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.autocast(self.device.type, enabled=use_amp):
                logits = self.model(**batch).logits
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.cfg.labels)))

    # ------------------------------------------------------------------ training
    def _loss_fn(self, y_train):
        c = self.cfg
        if c.loss == "bce":
            return nn.BCEWithLogitsLoss()
        if c.loss == "weighted_bce":
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight_sqrt(y_train, c.pos_weight_cap).to(self.device))
        if c.loss == "focal":
            freq = torch.tensor(y_train.mean(0), dtype=torch.float32)
            alpha = (1 - freq).clamp(0.25, 0.99)    # rarer label -> more weight on positives
            return FocalLoss(alpha, c.focal_gamma).to(self.device)
        raise ValueError(c.loss)

    def fit(self, train_texts, y_train, val_texts, y_val, out_dir: str | Path | None = None, log=print):
        c = self.cfg
        set_seed(c.seed)
        loss_fn = self._loss_fn(np.asarray(y_train))
        dl = DataLoader(PassageDataset(train_texts, y_train), batch_size=c.batch_size, shuffle=True,
                        collate_fn=_collate(self.tokenizer, c.max_length))
        steps = math.ceil(len(dl) / c.grad_accum) * c.epochs
        no_decay = ("bias", "LayerNorm.weight")
        params = [
            {"params": [p for n, p in self.model.named_parameters() if not any(k in n for k in no_decay)],
             "weight_decay": c.weight_decay},
            {"params": [p for n, p in self.model.named_parameters() if any(k in n for k in no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(params, lr=c.lr)
        sched = get_linear_schedule_with_warmup(opt, int(c.warmup_ratio * steps), steps)
        use_amp = c.fp16 and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, bad = -1.0, 0
        for epoch in range(1, c.epochs + 1):
            self.model.train()
            t0, total = time.time(), 0.0
            for step, batch in enumerate(dl, 1):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                labels = batch.pop("labels")
                with torch.autocast(self.device.type, enabled=use_amp):
                    logits = self.model(**batch).logits
                loss = loss_fn(logits.float(), labels) / c.grad_accum
                scaler.scale(loss).backward()
                if step % c.grad_accum == 0 or step == len(dl):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                total += loss.item() * c.grad_accum
            pv = self.predict_proba(val_texts)
            thr = tune_thresholds(np.asarray(y_val), pv, min_support=c.min_support_threshold)
            s_tuned = summary(np.asarray(y_val), binarize(pv, thr["thresholds"]), pv)
            s_05 = summary(np.asarray(y_val), binarize(pv, 0.5))
            rec = {"epoch": epoch, "train_loss": round(total / len(dl), 4), "seconds": round(time.time() - t0),
                   "val_macro_f1_tuned": s_tuned["macro_f1"], "val_micro_f1_tuned": s_tuned["micro_f1"],
                   "val_macro_f1_at_0.5": s_05["macro_f1"], "val_mean_ap": s_tuned["mean_avg_precision"]}
            self.history.append(rec)
            log(rec)
            if s_tuned["macro_f1"] > best:
                best, bad = s_tuned["macro_f1"], 0
                self.thresholds = np.asarray(thr["thresholds"])
                if out_dir:
                    self.save(out_dir, extra={"threshold_info": thr, "best_epoch": epoch})
            else:
                bad += 1
                if bad >= c.patience:
                    log(f"early stop after epoch {epoch}")
                    break
        if out_dir:
            self.model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(self.device)
        return self

    # ------------------------------------------------------------------ persistence
    def save(self, out_dir, extra: dict | None = None):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out)
        self.tokenizer.save_pretrained(out)
        (out / "thresholds.json").write_text(json.dumps(dict(zip(self.cfg.labels, map(float, self.thresholds))), indent=2))
        info = {"config": asdict(self.cfg), "history": self.history, **(extra or {})}
        (out / "model_info.json").write_text(json.dumps(info, indent=2, default=str))

    @classmethod
    def load(cls, path, device=None) -> "TransformerClauseModel":
        path = Path(path)
        info = json.loads((path / "model_info.json").read_text()) if (path / "model_info.json").exists() else {}
        cfg = TrainConfig(**{**info.get("config", {}), "model_name": str(path)})
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        self = cls(cfg, model=model, tokenizer=tok, device=device)
        if (path / "thresholds.json").exists():
            t = json.loads((path / "thresholds.json").read_text())
            self.thresholds = np.array([t[l] for l in cfg.labels])
        self.history = info.get("history", [])
        return self


def expand_to_41(probs: np.ndarray, labels: list[str]) -> np.ndarray:
    """Place a subset model's columns into a 41-wide matrix (other columns = NaN)."""
    out = np.full((probs.shape[0], len(LABELS)), np.nan, dtype=np.float32)
    for j, lab in enumerate(labels):
        out[:, LABELS.index(lab)] = probs[:, j]
    return out
