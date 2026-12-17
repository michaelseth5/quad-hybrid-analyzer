# Audit of the original repository

Repository: `Break-Through-Tech/Accenture-1K-contract-review-challenge` (branch `main`, cloned 2026-12-17).
Every claim below was checked against the repository files or by re-running the code. Where
the presentation and the repository disagree, the repository wins.

## 1. What the repository actually contains

| Area | File | Status |
|---|---|---|
| Data | `data/CUADv1.json`, `train_separate_questions.json` (408), `test.json` (102), `category_descriptions.csv`, `cuad-v1.zip` | Present. Note the official 408/102 split, not the team split. |
| EDA | `notebooks/Naavya_Vig_BTT_EDA_Notebook.ipynb` | Present |
| Chunking + split | `notebooks/aditi_kamath_splitting_data_part_2.ipynb` | Present. 512-token windows, 64-token overlap, seed-42 contract split. |
| Tokenization | `notebooks/Yutika_Deshpande_Task_9_Dataset_Preparation_Tokenization.ipynb` | Present |
| TF-IDF | `notebooks/Naavya_Vig_BTT_Accenture_1K_UPDATED.ipynb` | Present, with outputs |
| DistilRoBERTa | `notebooks/stage_1_michael_katongole,_cuad_distilroberta_capstone_2.py` | **Architecture scaffold only**: trains on 2 placeholder sentences, `max_length=256`, no real data |
| Weighted loss | `notebooks/Sameeksha_Mehrotra_Class_Imbalance_Optimization_Capstone_2.ipynb` + `class_imbalance_per_category.csv` | Present. This is the source of the 0.370 number. |
| Risk validation | `notebooks/Task3_Risk_Validation.ipynb`, `advisor_ranking_sheet.csv`, `results/*.csv`, `docs/Task3_Risk_Validation_Writeup.md` | Present |
| Michael's notebook | `notebooks/Michael_Katongole_BTT_Accenture_1K.ipynb` | Present; TF-IDF work on the official split |
| **Not in the repo** | end-to-end pipeline (`contract_pipeline.py`), calibrated checkpoint `CUAD_Classifier_v1`, `thresholds.json`, `model_info.json`, the original Colab chunking notebook | Referenced in docs only. Checkpoint is on the team Drive. |

## 2. Facts verified by re-running

| Claim | Verified? | How |
|---|---|---|
| Split: 11,500 / 1,998 / 1,226 passages, 408 / 51 / 51 contracts, no overlap | **Yes, exactly** | `quad_hybrid/data.py` reproduces it; per-category passage counts match the team CSV for all 41 labels |
| 61.8% of train passages have no clause | Yes (0.618) | |
| TF-IDF validation macro-F1 0.482, micro 0.582, 4 zero categories | Yes: 0.485 / 0.581 / 4 | Small per-category drift (max 0.084, Volume Restriction) from scikit-learn version differences |
| DistilRoBERTa validation macro 0.370, micro 0.491 | Not re-run (no GPU, Hub blocked here) | Taken from `class_imbalance_per_category.csv`; consistent with it |
| 30 / 7 / 4 winners, oracle macro ≈ 0.494 | Yes: 30 / 7 / 4, 0.4937 | `configs/historical_validation_f1.csv` |
| Risk: Spearman 0.50 vs 0.37, agreement 34% vs 53%, kappa 0.20 vs 0.24, High recall 1/15 vs 4/15 | **Yes, exactly** | `scripts/validate_risk.py` reimplements both scorers |

## 3. Problems found that the brief did not list

1. **The 0.370 DistilRoBERTa result used a flat 0.5 threshold, no LR schedule, no warmup, 2 epochs.**
   The TF-IDF 0.482 also used the default 0.5 cut-off. Both numbers are threshold-dependent,
   so "TF-IDF wins 30 categories" is partly a statement about thresholds.
2. **Validation supports are tiny for many categories.** Affiliate License-Licensor: 3 positive
   passages. Price Restrictions: 3. Unlimited License: 2. Third Party Beneficiary: 4. Per-category
   "winners" on 2-6 positives are mostly noise (see the contract-bootstrap win probabilities
   computed by `routing.build_routes`).
3. **The test split cannot evaluate several categories.** Source Code Escrow has **0** positive test
   passages; Price Restrictions and Unlimited License have **1**. Any held-out claim for them is
   meaningless. Rare categories are therefore also evaluated with grouped 5-fold CV.
4. **The "zero F1" rare categories are not zero at a tuned threshold.** TF-IDF's out-of-fold F1 for
   the four unresolved categories is 0.22-0.39 when the threshold is chosen per category (CV).
5. **README wording vs. code on labeling.** The README says a passage is positive "if any part of a
   labeled span falls inside it". The code assigns a span to every window that fully contains it,
   otherwise only to the single window with the largest overlap. The new pipeline keeps the code's rule
   (for comparability) and documents it.
6. **Two spellings of category names** (question ids vs. `category_descriptions.csv`, e.g.
   "IP Ownership Assignment" vs. "Ip Ownership Assignment"), the root cause of limitation #5.
7. **CUAD files are ordered differently** in `CUADv1.json` vs. the train+test files. The seed-42 split
   depends on the train+test order, so the split must be rebuilt from those two files.

## 4. Retain / repair / retrain / replace

| Component | Decision | Why |
|---|---|---|
| CUAD data files (CC BY 4.0) | **Retain** | Source of truth; attribute The Atticus Project |
| Contract-level seed-42 80/10/10 split | **Retain** | Comparability with all historical numbers |
| 512/64 overlapping chunking + span-to-window rule | **Retain, re-implemented** | Same algorithm, now keeps span offsets for evidence evaluation |
| TF-IDF + OvR logistic regression config | **Retain** | Strongest model; same hyperparameters |
| Flat 0.5 thresholds | **Replace** | Per-category thresholds tuned on validation, with a shared fallback for categories with < 5 positives |
| DistilRoBERTa scaffold (`stage_1_...py`) | **Retrain / replace** | Training code rewritten: real data, 512 tokens everywhere, warmup schedule, early stopping on tuned macro-F1, focal-loss option, checkpoints save thresholds |
| Weighted BCE `sqrt(neg/pos)` | **Retain** as default loss | It worked (0.07 → 0.37) |
| Calibrated checkpoint on Drive | **Retrain** | Not in the repo, unknown provenance; retrain with the new script |
| End-to-end pipeline (256-token, 2nd scorer, wrong names, official test.json) | **Replace** | `quad_hybrid/engine.py` + `api/main.py` |
| `RISK_CONFIG` + Task 3 text rules | **Replace** with one scorer (`risk.py`) | Removes duplicate logic and name mismatches; adds contract-type-aware missing-clause rules |
| Advisor sheet + validation harness | **Retain** | Reused as a regression test for scorers; v2 results on it are in-sample |
| EDA notebook, figures | **Retain** as reference | |

## 5. Permissions

The original repository has no open-source license. This project re-implements the team's
algorithms in new code rather than copying files, but the chunking rule, the split procedure,
the TF-IDF configuration and the two legacy risk scorers in `scripts/validate_risk.py` follow
teammates' designs. **Get written OK from the team (Sameeksha, Aditi, Naavya, Yutika, Giovanna)
and from Break Through Tech / Accenture before making this repository public**, and credit them
in the README either way. CUAD itself is CC BY 4.0 and may be redistributed with attribution.
