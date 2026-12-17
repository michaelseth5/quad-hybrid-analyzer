"""Tokenizer loading with an offline fallback.

Chunk boundaries depend on the tokenizer. The team chunked with the
`distilroberta-base` fast tokenizer. RoBERTa uses GPT-2's byte-level BPE merges,
so segmentation and character offsets are identical to GPT-2 BPE; only the integer
ids differ. For chunking we only need segmentation + offsets, so when the Hugging
Face Hub is unreachable we build an equivalent tokenizer from the bundled GPT-2 BPE
files (MIT-licensed copy shipped with the `gpt-3-encoder` npm package).

Use `load_hf_tokenizer` (real ids) for model training/inference.
"""
from __future__ import annotations

import functools
import logging
from pathlib import Path

log = logging.getLogger(__name__)
BPE_DIR = Path(__file__).parent / "assets" / "bpe"
MODEL_NAME = "distilbert/distilroberta-base"


class _OffsetTokenizer:
    """Minimal interface used by chunking: returns (ids, offsets) for a string."""

    def __init__(self, backend, name: str, raw: bool = False):
        self._backend = backend
        self.name = name
        self._raw = raw

    def encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        if self._raw:  # raw tokenizers object (offline path)
            enc = self._backend.encode(text, add_special_tokens=False)
            if hasattr(enc, "offsets"):                      # tokenizers 0.x
                return enc.ids, [tuple(o) for o in enc.offsets]
            return list(enc.ids), byte_level_offsets(text, self._backend.tokenize(text, add_special_tokens=False))
        enc = self._backend(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte <-> printable-unicode table used by byte-level BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_OF = {v: k for k, v in _bytes_to_unicode().items()}
_WS = {ord(" ")}  # tokenizers 0.x trim_offsets strips spaces only, not newlines


def byte_level_offsets(text: str, tokens: list[str]) -> list[tuple[int, int]]:
    """Character offsets for byte-level BPE tokens, with leading/trailing whitespace trimmed
    (same result as `trim_offsets=True` in tokenizers 0.x, which tokenizers 1.0 no longer returns)."""
    data = text.encode("utf-8")
    char_at = []                                  # byte index -> char index
    for i, ch in enumerate(text):
        char_at.extend([i] * len(ch.encode("utf-8")))
    char_at.append(len(text))
    out, pos = [], 0
    for tok in tokens:
        b = bytes(_BYTE_OF[c] for c in tok)
        start, end = pos, pos + len(b)
        pos = end
        s, e = start, end
        while s < e and data[s] in _WS:
            s += 1
        while e > s and data[e - 1] in _WS:
            e -= 1
        if s == e:                                # all-whitespace token: zero-width span at its end (0.x behaviour)
            out.append((char_at[end], char_at[end]))
        else:
            out.append((char_at[s], char_at[e - 1] + 1))
    return out


@functools.lru_cache(maxsize=2)
def load_chunking_tokenizer(prefer_hub: bool = True) -> _OffsetTokenizer:
    if prefer_hub:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
            tok.model_max_length = 10**9  # silence long-sequence warnings while chunking
            return _OffsetTokenizer(tok, f"hf:{MODEL_NAME}")
        except Exception as exc:  # offline, blocked, or transformers missing
            log.info("Hub tokenizer unavailable (%s); using bundled BPE files.", type(exc).__name__)
    # Build a standard tokenizer.json spec and load it with Tokenizer.from_str: the one loader
    # that works on tokenizers 0.x and 1.x (1.0 removed ByteLevelBPETokenizer and BPE.from_file).
    import json as _json

    from tokenizers import Tokenizer

    vocab = _json.loads((BPE_DIR / "encoder.json").read_text(encoding="utf-8"))
    merges = [ln for ln in (BPE_DIR / "vocab.bpe").read_text(encoding="utf-8").splitlines()
              if ln and not ln.startswith("#version")]
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    spec = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
            "pre_tokenizer": byte_level, "post_processor": byte_level, "decoder": byte_level,
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                      "vocab": vocab, "merges": merges}}
    tok = Tokenizer.from_str(_json.dumps(spec))
    if hasattr(tok, "compile"):          # tokenizers >= 1.0 encodes through a compiled tokenizer
        tok = tok.compile()
    return _OffsetTokenizer(tok, "bundled-gpt2-bpe", raw=True)


def load_hf_tokenizer(model_name: str = MODEL_NAME):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, use_fast=True)
