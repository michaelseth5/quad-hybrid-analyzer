"""CUAD loading, overlapping passage chunking, passage labeling and contract-level splits.

Reproduces the team's processing (Aditi's splitting notebook) exactly, so passage counts
match the historical experiments: 11,500 train / 1,998 validation / 1,226 test passages
from 408 / 51 / 51 contracts.

Differences from the original are additive:
- every passage keeps its character span and the gold answer spans it contains (for
  span-level evidence evaluation),
- contract-level gold labels are produced alongside passage labels,
- split membership is asserted, not just printed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import LABEL_TO_ID, LABELS, category_from_qa_id
from .tokenizer_utils import load_chunking_tokenizer

SEED = 42
MAX_LENGTH = 512
OVERLAP = 64


# --------------------------------------------------------------------------- loading
def load_contracts(data_dir: str | Path) -> list[dict]:
    """Load contracts in the order the team used: official train file, then official test file.

    Order matters: the seed-42 shuffle is applied to contract ids in this order.
    """
    data_dir = Path(data_dir)
    out = []
    for name in ("train_separate_questions.json", "test.json"):
        with open(data_dir / name) as fh:
            out.extend(json.load(fh)["data"])
    titles = [c["title"] for c in out]
    assert len(titles) == len(set(titles)) == 510, "expected 510 unique contracts"
    return out


def extract_annotations(contract: dict) -> list[dict]:
    anns = []
    for para in contract["paragraphs"]:
        for qa in para["qas"]:
            cat = category_from_qa_id(qa["id"])
            for ans in qa["answers"]:
                s = int(ans["answer_start"])
                anns.append({"category": cat, "start": s, "end": s + len(ans["text"]), "text": ans["text"]})
    return anns


# --------------------------------------------------------------------------- chunking
def create_chunks(context: str, tokenizer=None, max_length: int = MAX_LENGTH, overlap: int = OVERLAP) -> list[dict]:
    """Overlapping token windows over the full contract, as character spans.

    `max_length` includes the 2 special tokens RoBERTa adds, so each window holds
    max_length - 2 content tokens and consecutive windows share `overlap` tokens.
    """
    tokenizer = tokenizer or load_chunking_tokenizer()
    ids, offsets = tokenizer.encode_offsets(context)
    content = max_length - 2
    step = content - overlap
    chunks = []
    if not ids:
        return chunks
    for chunk_id, t0 in enumerate(range(0, len(ids), step)):
        t1 = min(t0 + content, len(ids))
        cs, ce = offsets[t0][0], offsets[t1 - 1][1]
        chunks.append({"chunk_id": chunk_id, "chunk_start": cs, "chunk_end": ce,
                       "chunk_text": context[cs:ce], "token_count": (t1 - t0) + 2})
        if t1 == len(ids):
            break
    return chunks


def label_chunks(chunks: list[dict], annotations: list[dict]) -> tuple[list[dict], list[dict]]:
    """Assign each gold span to every passage that fully contains it, else to the passage
    with the largest character overlap (same rule as the team's notebook)."""
    for c in chunks:
        c["labels"], c["spans"] = [], []
    unassigned = []
    for a in annotations:
        full = [c for c in chunks if a["start"] >= c["chunk_start"] and a["end"] <= c["chunk_end"]]
        if full:
            targets = full
        else:
            ov = [(min(a["end"], c["chunk_end"]) - max(a["start"], c["chunk_start"]), c) for c in chunks]
            ov = [x for x in ov if x[0] > 0]
            if not ov:
                unassigned.append(a)
                continue
            targets = [max(ov, key=lambda x: x[0])[1]]
        for c in targets:
            if a["category"] not in c["labels"]:
                c["labels"].append(a["category"])
            c["spans"].append({"category": a["category"], "start": a["start"], "end": a["end"]})
    return chunks, unassigned


def build_passages(contracts: list[dict], tokenizer=None) -> pd.DataFrame:
    tokenizer = tokenizer or load_chunking_tokenizer()
    rows = []
    for contract in contracts:
        context = contract["paragraphs"][0]["context"]
        chunks, unassigned = label_chunks(create_chunks(context, tokenizer), extract_annotations(contract))
        assert not unassigned, f"unassigned spans in {contract['title']}"
        for c in chunks:
            rows.append({"contract_id": contract["title"], **c})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- splitting
@dataclass(frozen=True)
class Split:
    train: frozenset
    validation: frozenset
    test: frozenset

    def of(self, contract_id: str) -> str:
        for name in ("train", "validation", "test"):
            if contract_id in getattr(self, name):
                return name
        raise KeyError(contract_id)


def contract_split(contract_ids: list[str], seed: int = SEED, frac=(0.8, 0.1)) -> Split:
    """Team's contract-level 80/10/10 split (np.random.default_rng(seed).shuffle)."""
    ids = np.array(list(dict.fromkeys(contract_ids)), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_tr, n_va = int(n * frac[0]), int(n * frac[1])
    split = Split(frozenset(ids[:n_tr]), frozenset(ids[n_tr:n_tr + n_va]), frozenset(ids[n_tr + n_va:]))
    assert not (split.train & split.validation or split.train & split.test or split.validation & split.test)
    return split


def multi_hot(label_lists) -> np.ndarray:
    y = np.zeros((len(label_lists), len(LABELS)), dtype=np.int8)
    for i, labs in enumerate(label_lists):
        for lab in labs:
            y[i, LABEL_TO_ID[lab]] = 1
    return y


def contract_gold(contracts: list[dict]) -> pd.DataFrame:
    """Contract x label presence matrix (1 if CUAD has at least one answer span)."""
    rows = {}
    for c in contracts:
        present = {a["category"] for a in extract_annotations(c)}
        rows[c["title"]] = [int(lab in present) for lab in LABELS]
    return pd.DataFrame.from_dict(rows, orient="index", columns=LABELS)


# --------------------------------------------------------------------------- cached dataset
@dataclass
class Dataset:
    passages: pd.DataFrame          # all passages, with a `split` column
    split: Split
    contract_labels: pd.DataFrame   # contract x 41
    contexts: dict                  # contract_id -> full text

    def frame(self, name: str) -> pd.DataFrame:
        return self.passages[self.passages["split"] == name].reset_index(drop=True)

    def y(self, name: str) -> np.ndarray:
        return multi_hot(self.frame(name)["labels"])


def prepare_dataset(data_dir: str | Path, cache: str | Path | None = None) -> Dataset:
    contracts = load_contracts(data_dir)
    contexts = {c["title"]: c["paragraphs"][0]["context"] for c in contracts}
    split = contract_split([c["title"] for c in contracts])
    cache = Path(cache) if cache else None
    if cache and cache.exists():
        passages = pd.read_pickle(cache)
    else:
        passages = build_passages(contracts)
        passages["split"] = passages["contract_id"].map(split.of)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            passages.to_pickle(cache)
    return Dataset(passages, split, contract_gold(contracts), contexts)
