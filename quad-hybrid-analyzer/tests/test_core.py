"""Unit tests that need no data download, no network and no trained artifacts."""
import io

import numpy as np
import pytest

from quad_hybrid.data import contract_split, create_chunks, label_chunks, multi_hot
from quad_hybrid.evaluate import binarize, bootstrap_ci, per_category, summary
from quad_hybrid.extract import extract_text, normalize_text
from quad_hybrid.labels import LABELS, category_from_qa_id, normalize_label
from quad_hybrid.models.rare import RuleDetector, split_sentences
from quad_hybrid.models.tfidf import TfidfClauseModel
from quad_hybrid.risk import infer_contract_type, score_clause, score_contract
from quad_hybrid.routing import HISTORICAL_ROUTES, combine
from quad_hybrid.thresholds import best_f1_threshold, tune_thresholds
from quad_hybrid.tokenizer_utils import load_chunking_tokenizer


# ------------------------------------------------------------------ labels
def test_label_normalization_fixes_old_mismatches():
    assert normalize_label("IP Ownership Assignment") == "Ip Ownership Assignment"
    assert normalize_label("Category: Notice Period to Terminate Renewal") == "Notice Period To Terminate Renewal"
    with pytest.raises(KeyError):
        normalize_label("Indemnification")          # not a CUAD category
    assert category_from_qa_id("ACME-LICENSE AGREEMENT__Governing Law") == "Governing Law"
    assert len(LABELS) == 41


# ------------------------------------------------------------------ chunking
def test_chunks_respect_512_and_overlap():
    tok = load_chunking_tokenizer(prefer_hub=False)
    text = " ".join(f"word{i}" for i in range(3000))
    chunks = create_chunks(text, tok)
    assert all(c["token_count"] <= 512 for c in chunks)
    assert chunks[0]["chunk_start"] == 0 and chunks[-1]["chunk_end"] == len(text)
    assert all(b["chunk_start"] < a["chunk_end"] for a, b in zip(chunks, chunks[1:]))   # windows overlap


def test_span_labels_go_to_containing_or_max_overlap_chunk():
    chunks = [{"chunk_start": 0, "chunk_end": 100}, {"chunk_start": 80, "chunk_end": 200}]
    anns = [{"category": "Parties", "start": 85, "end": 95, "text": ""},      # in both windows
            {"category": "Governing Law", "start": 150, "end": 260, "text": ""}]  # overhangs the end
    out, unassigned = label_chunks(chunks, anns)
    assert out[0]["labels"] == ["Parties"] and set(out[1]["labels"]) == {"Parties", "Governing Law"}
    assert not unassigned


def test_contract_split_is_disjoint_and_reproducible():
    ids = [f"c{i}" for i in range(510)]
    a, b = contract_split(ids), contract_split(ids)
    assert a == b and (len(a.train), len(a.validation), len(a.test)) == (408, 51, 51)
    assert not (a.train & a.test or a.train & a.validation or a.validation & a.test)


# ------------------------------------------------------------------ metrics / thresholds
def test_metrics_and_threshold_tuning():
    rng = np.random.default_rng(0)
    y = (rng.random((300, 41)) < 0.1).astype(int)
    p = np.clip(y * 0.6 + rng.random((300, 41)) * 0.5, 0, 1)
    s = summary(y, binarize(p, 0.5), p)
    assert 0 <= s["macro_f1"] <= 1 and s["categories_evaluated"] == int((y.sum(0) > 0).sum())
    t = tune_thresholds(y, p, min_support=5)
    assert len(t["thresholds"]) == 41
    assert summary(y, binarize(p, t["thresholds"]))["macro_f1"] >= s["macro_f1"] - 1e-9
    point, lo, hi = bootstrap_ci(y, binarize(p, 0.5), [f"k{i % 30}" for i in range(300)], n_boot=50)
    assert lo <= point <= hi


def test_low_support_category_uses_global_threshold():
    y = np.zeros((100, 2), int)
    y[:3, 0] = 1
    y[:40, 1] = 1
    t = tune_thresholds(y, np.random.default_rng(1).random((100, 2)), min_support=5)
    assert t["source"] == ["global", "per_category"]


def test_best_threshold_on_separable_data():
    t, f = best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert f == 1.0 and 0.2 < t <= 0.8


def test_per_category_rejects_wrong_label_count():
    with pytest.raises(ValueError):
        per_category(np.zeros((3, 2)), np.zeros((3, 2)))


# ------------------------------------------------------------------ routing
def test_historical_routes_and_fallback():
    assert sum(v == "distilroberta" for v in HISTORICAL_ROUTES.values()) == 7
    tf = np.full((2, 41), 0.1)
    rare = np.full((2, 41), np.nan)
    rare[:, LABELS.index("Most Favored Nation")] = 0.9
    unified, used = combine(HISTORICAL_ROUTES, {"tfidf": tf, "rare": rare})
    assert used["Parties"] == "tfidf"                     # transformer missing -> fallback, recorded
    assert used["Most Favored Nation"] == "rare" and unified[0, LABELS.index("Most Favored Nation")] == 0.9
    assert not np.isnan(unified).any()


# ------------------------------------------------------------------ tf-idf model
def test_tfidf_probabilities_and_explanations():
    texts = ["governed by the laws of the State of New York"] * 5 + ["the licensee may audit the books"] * 5 + ["misc"] * 5
    y = multi_hot([["Governing Law"]] * 5 + [["Audit Rights"]] * 5 + [[]] * 5)
    m = TfidfClauseModel(vectorizer_kwargs={"min_df": 1}).fit(texts, y)
    p = m.predict_proba(["This Agreement is governed by the laws of New York"])
    assert p.shape == (1, 41) and p[0, LABELS.index("Governing Law")] > p[0, LABELS.index("Audit Rights")]
    assert any("laws" in t for t, _ in m.top_features("governed by the laws of New York", "Governing Law"))


# ------------------------------------------------------------------ rare rules
def test_rules_fire_and_respect_disclaimers():
    r = RuleDetector()
    assert r.match("Licensor shall be an intended third party beneficiary of this Agreement.", "Third Party Beneficiary")
    assert not r.match("There are no third party beneficiaries to this Agreement.", "Third Party Beneficiary")
    assert r.match("Customer is granted an unlimited number of Client Access Licenses.", "Unlimited/All-You-Can-Eat-License")
    assert r.match("Prices offered to Buyer shall be no less favorable than those offered to any other customer.",
                   "Most Favored Nation")
    assert len(split_sentences("First sentence is long enough here. Second sentence is also long enough.")) == 2


# ------------------------------------------------------------------ risk v2
def test_risk_contract_type_changes_missing_clause_risk():
    assert infer_contract_type("ACME_2019-EX-10.1-CONSULTING AGREEMENT") == "services"
    assert infer_contract_type("X-TRADEMARK LICENSE AGREEMENT") == "trademark_license"
    services = score_clause("Ip Ownership Assignment", None, "services")
    tm = score_clause("Ip Ownership Assignment", None, "trademark_license")
    assert services.level == "High" and tm.level == "Low"


def test_risk_text_rules():
    assert score_clause("Non-Compete", "anywhere in the world for two (2) years", "other").level == "High"
    assert score_clause("Cap On Liability", "liability shall not exceed $1,000,000", "services").level == "Low"
    assert score_clause("Uncapped Liability", "except for fraud or gross negligence", "other").level == "Medium"
    assert score_clause("Renewal Term", "The parties may negotiate an extension.", "other").level == "Low"


def test_uncertain_is_not_scored_as_missing():
    clauses = {"Cap On Liability": {"status": "possible", "text": None},
               "Governing Law": {"status": "not_detected_unreliable", "text": None}}
    r = score_contract(clauses, "services")
    assert r.score == 0 and len(r.review_flags) == 2
    r2 = score_contract({"Cap On Liability": {"status": "not_detected", "text": None}}, "services")
    assert r2.level == "High"


# ------------------------------------------------------------------ extraction
def test_extract_txt_and_docx():
    assert extract_text(b"Hello\r\n\r\n\r\nWorld", "a.txt") == "Hello\n\nWorld"
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("This Agreement is governed by Texas law.")
    buf = io.BytesIO()
    d.save(buf)
    assert "Texas" in extract_text(buf.getvalue(), "c.docx")
    assert normalize_text("termi-\nnation") == "termination"
    with pytest.raises(ValueError):
        extract_text(b"x", "file.xyz")


def test_version_independent_offsets_match_tokenizers_0x():
    """The offset math used on tokenizers >= 1.0 must reproduce 0.x offsets exactly."""
    from quad_hybrid.tokenizer_utils import byte_level_offsets

    tok = load_chunking_tokenizer(prefer_hub=False)._backend
    text = "EXHIBIT 10.6\n\n   DISTRIBUTOR  AGREEMENT \u00e9t\u00e9 \u2014 $1,000\t(the \"Agreement\")\n\nEnd.  "
    enc = tok.encode(text, add_special_tokens=False)
    if not hasattr(enc, "offsets"):
        pytest.skip("tokenizers >= 1.0 installed; covered by the default path")
    assert byte_level_offsets(text, enc.tokens) == [tuple(o) for o in enc.offsets]
