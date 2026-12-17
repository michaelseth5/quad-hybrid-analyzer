> **New: [QUAD Hybrid Analyzer](quad-hybrid-analyzer/)** - Michael Katongole's extension of this project (hybrid clause routing, rare-clause detector, risk v2, API). The original team project follows below. Copied from [Break-Through-Tech/Accenture-1K-contract-review-challenge](https://github.com/Break-Through-Tech/Accenture-1K-contract-review-challenge).

# Explainable Contract Risk Triage with CUAD: Accenture × Break Through Tech AI Studio

A clause-detection and risk-triage system for commercial contracts, built for **Accenture** in the Break Through Tech AI Studio (Fall 2026). It finds 41 types of contract clauses, shows the contract text behind each one, and applies transparent rules so reviewers can start with the riskiest contracts.

---

### 👥 **Team Members**

| Name | GitHub Handle | Contribution |
|---|---|---|
| Sameeksha Mehrotra | [@sameeksha-mehrotra](https://github.com/sameeksha-mehrotra) | Class-imbalance analysis, weighted-loss training (macro-F1 0.07 → 0.37), risk-score validation against advisor rankings |
| Michael Katongole | [@michaelseth5](https://github.com/michaelseth5) | TF-IDF baseline, DistilRoBERTa architecture, end-to-end pipeline |
| Yutika Deshpande | [@yd659](https://github.com/yd659) | Dataset preparation, tokenization and label encoding, risk scorer |
| Naavya Vig | [@NaavyaV](https://github.com/NaavyaV) | EDA, TF-IDF experiments, GPU training and threshold calibration, risk scorer |
| Aditi Kamath | [@aditikamath2](https://github.com/aditikamath2) | Contract-level data splits, evaluation and threshold tuning, risk validation |
| Giovanna Rodriguez | [@Kraehe](https://github.com/Kraehe) | Evaluation and error analysis, end-to-end pipeline, roadmap |

---

## 🎯 **Project Highlights**

- Built a **multi-label clause classifier** for all 41 CUAD clause types, comparing a **TF-IDF + logistic regression** baseline with a fine-tuned **DistilRoBERTa** transformer.
- Found that the simpler **TF-IDF baseline won on 30 of 41 clause types** (macro-F1 48.2% vs. 37.0%), while DistilRoBERTa won on names, parties and dates, where context matters most.
- Fixed a severe **class-imbalance** failure: standard training scored zero on 37 of 41 clause types; **weighted loss** cut that to 7 and raised macro-F1 from **0.07 to 0.37**.
- Designed **explainable, rule-based risk triage** and validated it against **32 clauses scored by our Accenture advisor**: rules that read the clause text ranked clauses closest to the expert (Spearman ρ = 0.50 vs. 0.37).

---

## 👩🏽‍💻 **Setup and Installation**

All notebooks run in **Google Colab** (a free T4 GPU is enough for DistilRoBERTa) or locally with Python 3.10+.

1. **Clone the repository**
   ```bash
   git clone https://github.com/Break-Through-Tech/Accenture-1K-contract-review-challenge.git
   cd Accenture-1K-contract-review-challenge
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Get the data.** CUAD v1 is already in `data/`: `CUADv1.json`, `train_separate_questions.json` (408 contracts) and `test.json` (102 contracts). See `data/README.md` for the format.
4. **Run the notebooks in this order** (in Colab: File → Open notebook → GitHub, then paste the repo URL):

   | Step | Notebook | What it produces |
   |---|---|---|
   | 1 | `notebooks/Naavya_Vig_BTT_EDA_Notebook.ipynb` | Exploratory data analysis |
   | 2 | `notebooks/Yutika_Deshpande_Task_9_Dataset_Preparation_Tokenization.ipynb` | Tokenized 512-token passages with multi-label targets |
   | 3 | `notebooks/aditi_kamath_splitting_data_part_2.ipynb` | Contract-level train / validation / test splits (seed 42) |
   | 4 | `notebooks/Naavya_Vig_BTT_Accenture_1K_UPDATED.ipynb` | TF-IDF baseline and per-category validation metrics |
   | 5 | `notebooks/Sameeksha_Mehrotra_Class_Imbalance_Optimization_Capstone_2.ipynb` | DistilRoBERTa with standard vs. weighted loss |
   | 6 | `notebooks/Task3_Risk_Validation.ipynb` | Risk-score validation against advisor rankings (upload `advisor_ranking_sheet.csv` first) |

5. **Trained model (optional).** The fine-tuned checkpoint (`CUAD_Classifier_v1`, with `thresholds.json` and `model_info.json`) is too large for GitHub and lives on the team's shared Google Drive. Request access from the team to run the end-to-end pipeline.

---

## 🏗️ **Project Overview**

**Program.** This project was completed in the Break Through Tech AI Studio, where AI/ML Fellows solve a real business problem for a host company over a semester.

**Host company and objective.** For **Accenture**, we built a system that (1) detects which of CUAD's 41 clause types appear in a contract, (2) points to the exact text as evidence, and (3) turns those findings into a **provisional, explainable risk level** so reviewers know where to look first.

**Scope.** Clause detection and risk triage on English commercial contracts from SEC filings. The system supports human review; it does not give legal conclusions.

**Why it matters.**
- **Contracts are long:** the average CUAD contract is about 7,900 words (around 16 pages), and the longest runs about 95 pages.
- **What matters is a small share:** only about 12% of a contract's text is one of the 41 clause types reviewers look for.
- **Review is expensive:** lawyers at large US firms typically bill $500–$900 an hour (Hendrycks et al., 2021).
- **Risky terms are common:** nearly 1 in 4 training contracts contains uncapped-liability language.

Triage that ranks contracts and shows its evidence lets reviewers spend their time on the contracts that need it most.

---

## 📊 **Data Exploration**

### Dataset
- **Source:** [Contract Understanding Atticus Dataset (CUAD) v1](https://www.atticusprojectai.org/cuad) from The Atticus Project, licensed CC BY 4.0.
- **Size:** 510 commercial contracts, **41 clause categories** and **13,000+ expert annotations**.
- **Structure:** SQuAD-style JSON. Each contract has 41 questions (one per clause type), and each answer is a highlighted span of contract text, or empty if the clause is absent.

### Preprocessing and assumptions
- **Chunking:** contracts were split into overlapping **512-token passages** (the transformer's input limit). That produced about 11,500 training passages, each labeled with every clause type it contains (multi-label).
- **Contract-level split:** passages were split **80 / 10 / 10 by contract** (seed 42), so no contract appears in more than one split. This avoids leakage between overlapping passages from the same contract. Model comparisons use the **1,998-passage validation split**.
- **Assumption:** a passage counts as containing a clause type if any part of a labeled span falls inside it.

### EDA insights

![Training passages per clause type](assets/class_imbalance.png)

*Figure 1. The data is heavily imbalanced. 61.8% of training passages contain none of the 41 clause types. 19 clause types are "rare" (in under 1% of passages), and the rarest, Price Restrictions, appears in only 20 passages.*

Key takeaways:
- **Most of a contract is standard language,** so a model can look accurate by predicting "no clause" almost everywhere.
- **Common clause types are the "who and when" fields:** Parties, Document Name and the dates. Many business-critical clauses, like Uncapped Liability (101 passages) and Most Favored Nation (25), are rare.
- **CUAD has no Indemnification category,** even though our advisor named it as a top contract risk.

---

## 🧠 **Model Development**

### Why these methods
| Method | Why we chose it |
|---|---|
| **TF-IDF + logistic regression** (one-vs-rest) | Fast, inspectable baseline. Legal clauses reuse distinctive phrases ("governed by the laws of," "escrow agent"), which word weights capture well. |
| **DistilRoBERTa** (fine-tuned, 41 sigmoid outputs) | A compact pretrained transformer that reads words in context, small enough to train on a Colab GPU. |
| **Weighted binary cross-entropy** | Makes a missed clause cost more for rare clause types, so the model stops defaulting to "no clause." |
| **Rule-based risk scoring** | CUAD has no risk labels to train on. Rules are transparent, so reviewers and experts can see and adjust why a contract was flagged. |

### Architecture

```
Contract text → 512-token passages → Clause classifier (41 labels) → Evidence (source text) → Risk rules → Ranked review register
```

### Training setup
- **Data:** contract-level 80 / 10 / 10 split. Validation was used for comparison and threshold tuning; the test split was held out.
- **DistilRoBERTa:** `distilbert/distilroberta-base`, max length 512, AdamW (learning rate 2e-5), batch size 16, 2 epochs in the class-imbalance experiments. Loss weights per clause type were `pos_weight = sqrt(negatives / positives)`, which caps the boost at about 24× and keeps training stable (raw ratios reach about 575:1).
- **Thresholds:** 0.5 by default, plus per-category thresholds tuned on validation in the calibrated classifier.
- **Metrics:** **macro-F1** (every clause type counts equally, so rare types matter) and **micro-F1** (pooled, so frequent types dominate).

### Risk scoring
Two rule sets turn detected clauses into Low / Medium / High:
- **Category weights (`RISK_CONFIG`):** points for which clause types are present or missing, e.g. uncapped liability or a missing liability cap.
- **Text-aware rules:** these also read the clause text, e.g. a liability cap with or without a dollar amount, one-sided vs. mutual termination, and automatic renewal with or without a notice window. They are built from the red flags our advisor described.

---

## 🧾 **Code Highlights**

| File | What it does |
|---|---|
| `notebooks/Yutika_Deshpande_Task_9_Dataset_Preparation_Tokenization.ipynb` | Parses CUAD JSON, extracts clause categories from question IDs, chunks contracts into 512-token passages, and builds multi-label targets |
| `notebooks/aditi_kamath_splitting_data_part_2.ipynb` | Splits by contract ID (seed 42) and checks that no contract leaks across splits |
| `notebooks/Naavya_Vig_BTT_Accenture_1K_UPDATED.ipynb` | Trains the TF-IDF + logistic regression baseline and reports per-category precision, recall and F1, plus false-positive and false-negative analysis |
| `notebooks/stage_1_michael_katongole,_cuad_distilroberta_capstone_2.py` | DistilRoBERTa fine-tuning script for multi-label clause detection |
| `notebooks/Sameeksha_Mehrotra_Class_Imbalance_Optimization_Capstone_2.ipynb` | Compares standard vs. weighted BCE; saves per-category metrics to `class_imbalance_per_category.csv` |
| `notebooks/Task3_Risk_Validation.ipynb` | `score_clause` (text-aware rules) and `score_clause_team` (`RISK_CONFIG`); agreement metrics, sensitivity analysis and error analysis vs. advisor scores |
| `notebooks/advisor_ranking_sheet.csv` | 32 test-split clause excerpts with the advisor's 1–5 risk scores and notes |

---

## 📈 **Results & Key Findings**

### 1. Clause detection: the baseline leads

| Model (validation, 1,998 passages) | Macro-F1 | Micro-F1 |
|---|---|---|
| **TF-IDF + logistic regression** | **48.2%** | **58.2%** |
| DistilRoBERTa (weighted loss, 2 epochs) | 37.0% | 49.1% |

![Per-category F1 comparison](assets/model_comparison.png)

*Figure 2. F1 difference by clause type. TF-IDF won on 30 types, especially those with distinctive wording (Source Code Escrow, Rofr/Rofo/Rofn, Governing Law). DistilRoBERTa won on 7, mainly Document Name, Agreement Date, Expiration Date, Parties and Effective Date, where context separates similar-looking text. 4 rare types scored 0 for both models.*

### 2. Weighted loss fixed the "predict nothing" failure

![Standard vs. weighted loss](assets/weighted_loss.png)

*Figure 3. With standard loss, DistilRoBERTa scored zero on every less-common and rare clause type. Weighting raised mean F1 in all three groups and cut zero-score types from 37 to 7. The tradeoff is more false positives (lower precision).*

### 3. Risk scoring vs. expert judgment

Our Accenture advisor scored 32 clauses (from contracts the model never trained on) from 1 to 5. He rated 15 High, 4 Medium and 13 Low.

| Metric | Text-aware rules | `RISK_CONFIG` |
|---|---|---|
| Spearman ρ (95% CI) | **0.50** (0.21 – 0.71) | 0.37 (0.06 – 0.64) |
| Same level as advisor | 34% | 53% |
| Weighted kappa | 0.20 | 0.24 |
| High-risk recall | 1 / 15 | 4 / 15 |
| Items per level (Low / Med / High) | 13 / 16 / 3 | 27 / 0 / 5 |

- **Text-aware rules rank clauses most like the expert,** but **both rule sets miss most High-risk clauses.** The text-aware rules put 9 of the 15 at Medium, just under the High cutoff.
- **`RISK_CONFIG` never assigns Medium.** Its higher level agreement comes mostly from labeling almost everything Low.
- **Advisor insight:** whether a missing clause is risky depends on the agreement type. A missing IP assignment scored 5 in a consulting agreement, but 2 in a trademark license.

Full results and per-item error analysis are in `results/` and `docs/Task3_Risk_Validation_Writeup.md`.

---

## 💬 **Discussion and Reflection**

**What worked**
- **Per-category evaluation.** A single overall score hid the real problem: the first transformer scored zero on 37 of 41 clause types. Looking at each type separately is what led us to weighted loss.
- **A strong simple baseline.** TF-IDF set a high bar and showed that legal language is very formulaic, so keyword features go a long way.
- **Expert validation.** Having our advisor score clauses independently exposed gaps no metric on CUAD could: rules for long renewal lock-ins, contradictory notice periods, and short termination notice in long deals.

**What didn't, and why**
- **DistilRoBERTa underperformed** because it was lightly trained: 2 epochs, a single 0.5 threshold, and contracts truncated at 512-token windows. It needs more tuning, not a different conclusion about transformers.
- **Rare clause types stayed hard.** 7 types still scored zero with only 20–33 training passages each.
- **The end-to-end demo rated all 102 contracts "Medium."** The pipeline's rules weren't yet calibrated (some category names didn't match CUAD labels, and missing-clause penalties applied to almost every contract). Also, many of the official test contracts were in the team's training split, so the demo shows the workflow, not accuracy.

---

## 🚀 **Next Steps**

- **Validate the comparison:** train DistilRoBERTa longer, tune per-category thresholds, and evaluate both models on the held-out test split.
- **Improve rare clause types:** try focal loss, oversampling, or a legal-domain model such as Legal-BERT.
- **Calibrate risk with reviewers:** make missing-clause risk depend on contract type, add the rules our advisor's notes point to, lower the High cutoff (about 55), and test on new expert-scored clauses.
- **Fix and rerun the pipeline:** use a single scorer, CUAD's exact category names and calibrated thresholds, run on the test split, and report contract-level triage metrics.
- **Pilot the workflow** with intended users, and add an Indemnification category with new labeled data.

---

## 📝 **License**

This project was created for educational purposes as part of the Break Through Tech AI Studio and is not released under an open-source license. The CUAD dataset is © The Atticus Project and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

## 📄 **References**

- Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS Datasets and Benchmarks. [arXiv:2103.06268](https://arxiv.org/abs/2103.06268)
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT.* [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- Hugging Face Transformers: [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)
- scikit-learn: [scikit-learn.org](https://scikit-learn.org)

---

## 🙏 **Acknowledgements**

Thank you to **Adarsh Ravikumar** (Accenture), our Challenge Advisor, for his guidance and for scoring our risk-validation set, and to **Ananya Devarakonda**, our AI Studio Coach. Thank you also to Break Through Tech and Cornell Tech for the AI Studio program.
