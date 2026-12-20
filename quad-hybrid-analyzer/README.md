# QUAD Hybrid Analyzer

Hybrid legal clause detection and risk triage for commercial contracts. It extends
*Explainable Contract Risk Triage with CUAD* (Accenture × Break Through Tech AI Studio, Cornell Tech, Fall 2026).

It routes each of CUAD's 41 clause categories to the model that handles it best: TF-IDF +
logistic regression, DistilRoBERTa, or an experimental rare-clause detector. Every category gets a
status, evidence text and a reliability tier, and the results feed an explainable risk score.
**It supports human review. It is not legal advice.**

> **Status (stage 1, complete).** All models A-E trained and scored on held-out contracts
> (DistilRoBERTa on a Colab T4). Results: [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md). Audit of the original repo:
> [`docs/AUDIT.md`](docs/AUDIT.md).

## Headline results (held-out test split, 51 contracts)

| Model | Test macro-F1 [95% CI] | Test micro-F1 |
|---|---|---|
| A0 TF-IDF, flat 0.5 (original protocol) | 0.504 [0.453, 0.570] | 0.597 |
| A TF-IDF, validation-tuned thresholds | 0.518 [0.478, 0.582] | 0.640 |
| B DistilRoBERTa, 41 labels | 0.487 [0.450, 0.541] | 0.643 |
| C Hybrid 30/7 (TF-IDF + DistilRoBERTa) | 0.524 [0.482, 0.584] | 0.649 |
| D TF-IDF + 7-head DistilRoBERTa | 0.524 [0.484, 0.582] | 0.665 |
| E Hybrid 30/7 + rare detector | 0.556 [0.511, 0.604] | 0.650 |
| **E\* TF-IDF + rare detector, CPU only** | 0.550 [0.507, 0.596] | 0.640 |

No model beats tuned TF-IDF at 95% (contract bootstrap); the micro-F1 / precision gain from
threshold tuning is the robust result. DistilRoBERTa alone is weaker than TF-IDF, and most of the
hybrid's gain comes from the rare detector: the transformer adds about 0.006 macro-F1 for a GPU and
~12x latency. **Recommended default: E\* (CPU only).** See the report for the contract-recall
trade-off, the rare-category CV results, and why the risk levels need calibration.

## Quick start

```bash
git clone https://github.com/michaelseth5/quad-hybrid-analyzer.git
cd quad-hybrid-analyzer/quad-hybrid-analyzer
pip install -r requirements.txt
bash scripts/get_data.sh                  # CUAD v1 from The Atticus Project (CC BY 4.0)
bash scripts/run_all.sh                   # CPU pipeline, about 15 minutes on 2 cores
pytest                                    # 20 tests
QUAD_LOAD_TRANSFORMER=0 uvicorn api.main:app --port 8000
curl -X POST localhost:8000/analyze -H 'content-type: application/json' \
     -d '{"text": "This Agreement shall be governed by the laws of New York ...", "title": "Consulting Agreement"}'
```

GPU part (Models B, D, rare-focal): open `notebooks/QUAD_Hybrid_Colab.ipynb` in Colab with a T4.

## Pipeline

| Stage | Script | Output |
|---|---|---|
| 1 Data + split | `quad_hybrid/data.py` (called by every script) | `artifacts/passages.pkl` |
| 2 TF-IDF (Model A) | `scripts/train_tfidf.py` | `tfidf_41.joblib`, `probs/tfidf_*.npy` |
| 3 DistilRoBERTa (B, D) | `scripts/train_transformer.py` (GPU) | `distilroberta_41/`, `distilroberta_7/` |
| 4 Rare-clause experiment | `scripts/rare_clause_experiment.py` | `rare_detector.joblib`, `metrics/rare_*` |
| 5 Routing + thresholds | `scripts/build_hybrid.py --routing historical\|rebuilt` | `hybrid/{routing,thresholds,reliability}.json` |
| 6 Risk validation | `scripts/validate_risk.py --sheet advisor_ranking_sheet.csv` | `metrics/risk_*` |
| 7 Model comparison | `scripts/compare_models.py` | `metrics/model_comparison.csv`, `figures/*.png` |
| 8 Evidence + Model D check | `scripts/evaluate_evidence.py` | `metrics/evidence_and_D_check.json` |
| 9 Test-contract triage | `scripts/triage_test_contracts.py` | `metrics/test_contract_triage.csv` |

Rules that keep the evaluation honest:
- the contract-level split is the team's (seed 42); a contract never appears in two splits;
- routes, thresholds and the rare-detector choice are fixed on validation or grouped CV; test is scored after;
- models whose outputs don't exist are skipped, never estimated;
- the official CUAD `test.json` is never used for evaluation (it overlaps the team training split).

## Repository layout

```
quad_hybrid/          labels, data + chunking, tokenizer, thresholds, evaluation, routing,
  models/             tfidf.py, transformer.py, rare.py
  engine.py           unified 41-category inference + evidence + report
  risk.py             risk v2 (single scorer, contract-type aware)
  extract.py          PDF / DOCX / text extraction
api/main.py           FastAPI (/analyze, /analyze/file, /health)
scripts/              stage scripts above, get_data.sh, run_all.sh
configs/              historical per-category validation F1 (TF-IDF + DistilRoBERTa)
notebooks/            Colab notebook (GPU stages)
tests/                unit, API and transformer smoke tests
docs/                 AUDIT.md, TECHNICAL_REPORT.md
artifacts/            trained CPU models, metrics, figures (regenerable)
```

## Output statuses

| Status | Meaning |
|---|---|
| `present` | above threshold, detector reliable enough to assert |
| `possible` | near threshold, or found by an experimental detector: **review** |
| `not_detected` | below threshold and the detector finds ≥ 80% of these clauses at contract level |
| `not_detected_unreliable` | below threshold but the detector often misses it: absence not confirmed |

## Reproducibility

Python 3.10+. Seeds fixed (split 42, CV folds by contract, torch seed 42). Scikit-learn results drift
slightly across versions (TF-IDF validation macro-F1 0.485 here vs 0.482 historically). If the
Hugging Face Hub is unreachable, chunking falls back to bundled GPT-2 BPE files. RoBERTa uses the
same byte-level BPE merges, so window boundaries are identical (verified: passage counts match the
team's exactly). Model training and inference always use the real DistilRoBERTa tokenizer.

## Credits and licence

Original project team: Sameeksha Mehrotra, Michael Katongole, Yutika Deshpande, Naavya Vig, Aditi
Kamath, Giovanna Rodriguez. Advisor: Adarsh Ravikumar (Accenture). Coach: Ananya Devarakonda. This
repository re-implements team designs (chunking, split, TF-IDF config, legacy risk scorers). **Confirm
permission from the team and program before publishing** (see `docs/AUDIT.md`).

Data: CUAD v1 © The Atticus Project, CC BY 4.0. Hendrycks et al., *CUAD: An Expert-Annotated NLP
Dataset for Legal Contract Review*, NeurIPS 2021, arXiv:2103.06268. GPT-2 BPE files from the
`gpt-3-encoder` package (MIT).
