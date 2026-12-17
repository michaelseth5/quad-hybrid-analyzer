"""CPU smoke test for the transformer training loop with a tiny random-weight RoBERTa.

Proves the code path (tokenize at max_length, weighted/focal loss, schedule, threshold
tuning, checkpoint + thresholds.json + model_info.json, reload) works without a GPU or
network. Says nothing about accuracy.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from quad_hybrid.models.transformer import TrainConfig, TransformerClauseModel, expand_to_41  # noqa: E402
from quad_hybrid.tokenizer_utils import BPE_DIR  # noqa: E402


def _tiny(labels):
    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizerFast

    tok = RobertaTokenizerFast(vocab_file=str(BPE_DIR / "encoder.json"), merges_file=str(BPE_DIR / "vocab.bpe"))
    tok.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "cls_token": "<s>",
                            "sep_token": "</s>", "unk_token": "<unk>", "mask_token": "<mask>"})
    cfg = RobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=tok.pad_token_id + 70,  # RoBERTa offsets positions by pad id num_labels=len(labels),
                        pad_token_id=tok.pad_token_id, problem_type="multi_label_classification")
    cfg.num_labels = len(labels)
    torch.manual_seed(0)
    return RobertaForSequenceClassification(cfg), tok


@pytest.mark.parametrize("loss", ["weighted_bce", "focal"])
def test_train_save_reload(tmp_path, loss):
    labels = ["Governing Law", "Parties", "Most Favored Nation"]
    model, tok = _tiny(labels)
    cfg = TrainConfig(model_name="tiny", labels=labels, max_length=64, batch_size=4, epochs=2,
                      patience=5, loss=loss, fp16=False, min_support_threshold=2)
    texts = ["This Agreement shall be governed by the laws of New York."] * 6 + \
            ["between Acme Corp and Beta LLC (the Parties)."] * 6 + ["Payment terms apply."] * 8
    y = np.zeros((len(texts), 3), dtype=np.float32)
    y[:6, 0] = 1
    y[6:12, 1] = 1
    m = TransformerClauseModel(cfg, model=model, tokenizer=tok, device=torch.device("cpu"))
    m.fit(texts, y, texts, y, out_dir=tmp_path / "ckpt", log=lambda *_: None)

    for f in ("thresholds.json", "model_info.json", "config.json"):
        assert (tmp_path / "ckpt" / f).exists()
    assert set(json.loads((tmp_path / "ckpt" / "thresholds.json").read_text())) == set(labels)

    p = m.predict_proba(texts)
    assert p.shape == (len(texts), 3) and np.all((p >= 0) & (p <= 1))
    # long input is truncated at max_length, not an error
    assert m.predict_proba(["word " * 500]).shape == (1, 3)

    again = TransformerClauseModel.load(tmp_path / "ckpt", device=torch.device("cpu"))
    np.testing.assert_allclose(again.predict_proba(texts), p, atol=1e-5)
    wide = expand_to_41(p, labels)
    assert wide.shape == (len(texts), 41) and np.isnan(wide).sum() == len(texts) * 38
