# QUAD Hybrid Analyzer: technical report (stage 1)

Michael Seth Katongole · extends *Explainable Contract Risk Triage with CUAD* (Accenture × Break Through Tech AI Studio, Cornell Tech, Fall 2026)

**Status, 2026-12-17.** Stage 1 is complete for everything that runs on CPU. DistilRoBERTa
(Models B, C, D-transformer half, E) has **not been retrained yet**. The code is written and
smoke-tested, and has to run on a GPU (Colab notebook in `notebooks/`). Every number below
comes from a file in `artifacts/metrics/` produced by the scripts in this repository. None are
estimated or carried over unless labelled "historical".

## 1. Problem and scope

Detect which of CUAD's 41 clause categories appear in a commercial contract, show the text behind
each finding, flag what the system is unsure about, and rank contracts for human review. The
system supports reviewers. It does not give legal advice.

## 2. Data and protocol

- CUAD v1 (510 contracts, 41 categories, CC BY 4.0, The Atticus Project).
- Team split reproduced exactly: seed 42, contract level, 408 / 51 / 51 contracts,
  11,500 / 1,998 / 1,226 passages of ≤ 512 tokens with 64-token overlap. The official CUAD
  `test.json` is never used for evaluation (83 of its contracts are in the team training split).
- **Selection on validation only.** Thresholds, routes and the rare-detector choice were fixed
  before the test split was scored. The rare detector used grouped 5-fold CV over train+validation
  contracts, because validation has only 2-6 positives per rare category.
- **Test limits.** 51 contracts. Source Code Escrow has 0 test positives (excluded from test
  macro-F1, which therefore averages 40 categories). Price Restrictions and Unlimited License have 1.
- Uncertainty: 95% contract-level (cluster) bootstrap, 500 resamples.

## 3. Architecture

```
contract (PDF / DOCX / text) -> extract + normalize
  -> 512-token windows, 64 overlap (same tokenizer segmentation as training)
  -> TF-IDF + OvR LR (41)   -> routed categories
  -> DistilRoBERTa (41 or 7) -> routed categories (falls back to TF-IDF if no checkpoint)
  -> rare detector (4)      -> rules OR specialist LR
  -> unified 41-prob matrix -> per-category thresholds (validation)
  -> contract max-pooling   -> status: present | possible | not_detected | not_detected_unreliable
  -> evidence: top passages, best sentence, TF-IDF terms
  -> risk v2 (contract-type aware) -> JSON report / FastAPI
```

"Absent" is only reported when the routed detector's validation **contract-level recall ≥ 0.8**.
Otherwise the category reads `not_detected_unreliable`, and the risk scorer does not penalise it
as missing. The four rare categories are never reported as confidently absent.

## 4. Results

### 4.1 Clause detection (passage level)

| Model | Val macro-F1 | Test macro-F1 [95% CI] | Test micro-F1 | Test FP / FN | Test contract recall (micro) |
|---|---|---|---|---|---|
| A0 TF-IDF, flat 0.5 (historical protocol) | 0.485 | 0.504 [0.453, 0.568] | 0.597 | 692 / 223 | 0.882 |
| A TF-IDF, tuned thresholds | 0.570* | 0.518 [0.474, 0.581] | 0.640 | 347 / 314 | 0.803 |
| E* TF-IDF (37) + rare detector (4) | 0.584* | 0.551 [0.508, 0.604] | 0.641 | 355 / 309 | 0.808 |
| B DistilRoBERTa 41 | not run | not run | | | |
| C Hybrid 30/7 | not run | not run | | | |
| D Specialized 30 + 7 | not run | not run | | | |
| E Hybrid 30/7 + rare 4 | not run | not run | | | |

\* In-sample: thresholds were tuned on the same validation set. Only test numbers count.
E* is **not** Model E. It is what the hybrid does today with no transformer checkpoint: the 7
transformer routes fall back to TF-IDF.

Paired contract bootstrap on test macro-F1:
- A − A0: +0.014 [−0.011, +0.043], A better in 87% of resamples.
- E* − A: +0.033 [−0.006, +0.061], E* better in 90% of resamples.

**Neither gain is statistically established at 95%.** The robust gain from threshold tuning is
precision: micro-F1 rises from 0.597 to 0.640 and false positives halve. The cost is contract-level
recall, which drops from 0.88 to 0.80. For triage, where a missed clause costs more than an extra
flag, that trade should be a product decision. `thresholds.py` can target recall instead of F1.

Tuned thresholds hurt some low-support categories on test (Liquidated Damages, Affiliate
License-Licensor, Non-Disparagement drop to 0). That is overfitting to 3-8 validation positives.
Next step: raise `min_support` or shrink per-category thresholds toward the global one.

### 4.2 Unresolved categories (rare detector)

Grouped 5-fold CV, 459 train+validation contracts, out-of-fold:

| Category (CV positives) | TF-IDF AP / F1* | Rules ∪ specialist LR AP / F1* | Contract recall |
|---|---|---|---|
| Most Favored Nation (31) | 0.16 / 0.26 | 0.19 / 0.35 | 0.32 → 0.56 |
| Price Restrictions (23) | 0.18 / 0.25 | 0.12 / 0.25 | 0.14 → 0.36 |
| Third Party Beneficiary (37) | 0.27 / 0.39 | **0.51 / 0.67** | 0.28 → 0.72 |
| Unlimited License (24) | 0.16 / 0.22 | 0.31 / 0.52 | 0.13 → 0.50 |

\* F1 at the out-of-fold-optimal threshold (optimistic). Also compared: span retrieval (TF-IDF kNN
against gold spans, mean AP 0.09), specialist LR alone (0.22), rules alone (0.22), and two other
combinations. Locked choice: rules ∪ specialist LR (best mean AP 0.28).

Caveats:
- The rules were written from **training-split** spans. On the 51 clean validation contracts they
  score F1 0.60 (Third Party Beneficiary), 0.36 (MFN), 0 (Price Restrictions), 0 (Unlimited).
- Locked test result (scored once): MFN 3/4 found, Third Party Beneficiary 3/4, Price Restrictions
  1/1 with 5 false positives, Unlimited 1/1. With 1-4 positives these are anecdotes, not estimates.
- **Not run here** (need model downloads): sentence-transformer retrieval (`EmbeddingRetrieval` is
  implemented), Legal-BERT / DeBERTa fine-tuning, and DistilRoBERTa with focal loss
  (`--labels rare4 --loss focal`). Weak supervision and new expert-labelled examples are
  recommended next steps.

All four categories stay `experimental` in the output. They are surfaced as "possible" for review,
never as confident findings or confident absences.

### 4.3 Model D, TF-IDF half

Retraining TF-IDF on only its 30 routed labels gives probabilities identical to the masked 41-label
model (max difference 3e-8). One-vs-rest logistic regression trains each label independently, and
the vocabulary is fit on the same text. Reducing heads cannot help TF-IDF. Only the transformer half
of Model D can differ, because its encoder is shared across heads.

### 4.4 Evidence

On correctly flagged test passages (586), the single sentence chosen by the TF-IDF category model
overlaps a gold CUAD span **85.3%** of the time, against 14.0% for a random sentence from the same
passage. Weakest: Document Name (52%), Post-Termination Services (55%), Revenue/Profit Sharing (64%).
This narrows passage-level predictions toward clause spans (limitation #10), but it is not span
extraction. A QA-style span model (as in the CUAD paper) is the next step.

### 4.5 Risk scoring

The harness reproduces the team's published numbers exactly, then scores v2:

| Scorer (32 advisor items) | Spearman [95% CI] | Level agreement | Weighted κ | High recall |
|---|---|---|---|---|
| `RISK_CONFIG` (legacy) | 0.37 [0.05, 0.63] | 53% | 0.24 | 4/15 |
| Text-aware rules (legacy) | 0.50 [0.21, 0.72] | 34% | 0.20 | 1/15 |
| **v2 (in-sample)** | 0.82 [0.65, 0.91] | 84% | 0.85 | 12/15 |

**v2 is in-sample.** Its rules were written from the advisor's notes on these same 32 items, so this
measures fit, not accuracy. A fresh expert-scored set is required.

**Contract-level behaviour on the 51 test contracts.** The old pipeline rated all contracts Medium.
v2 rates 40 High, 10 Medium, 1 Low. That spread is no more useful. The main drivers are the
missing-cap penalty and Uncapped Liability, which scores High whenever detected, including on false
positives. Clause coverage behind the scores is good: 90.7% of gold clauses per contract are flagged
present or possible. Runtime is 0.65 s per contract on 2 CPU cores, 4.0 s worst case. **The
contract-level cut-offs cannot be calibrated without contract-level expert labels**, and they were
deliberately not tuned on the test set. The score still ranks contracts, but the High/Medium/Low
labels should not be shown to users until calibrated.

### 4.6 Efficiency (2 CPU cores, no GPU)

| | Value |
|---|---|
| TF-IDF fit (11,500 passages) | 11.5 s |
| TF-IDF inference | 0.35-0.41 ms / passage; 19.5 ms for a 52-passage contract |
| Rare detector inference | 117 ms for the same contract |
| Full engine (incl. evidence + risk) | 0.65 s / contract mean |
| Model size | TF-IDF 9.7 MB, rare detector 10.0 MB |
| Peak RSS (comparison script) | 271 MB |
| DistilRoBERTa | ~82M parameters; latency logged to `timing.json` when trained on Colab |

## 5. Fixes to the ten known limitations

| # | Limitation | Status |
|---|---|---|
| 1 | 2 epochs | Fixed in code (6 epochs, early stopping). Needs a GPU run. |
| 2 | Rare classes | Rare detector + focal-loss option; still weak, flagged experimental |
| 3 | Flat 0.5 threshold | Fixed: per-category thresholds with a low-support fallback |
| 4 | 256 vs 512 tokens | Fixed: 512 in chunking, training and inference |
| 5 | Name mismatches | Fixed: `labels.normalize_label`, one canonical list, tested |
| 6 | Duplicate risk logic | Fixed: one scorer (`risk.py`) |
| 7 | All contracts Medium | Changed, not fixed: now over-flags High. Needs contract-level labels. |
| 8 | Official test leakage | Fixed: only the team test split is used |
| 9 | Validation-only evaluation | Fixed: locked test evaluation + bootstrap CIs + grouped CV |
| 10 | No span extraction | Partly: sentence-level evidence, 85% overlap with gold spans |

## 6. What can and cannot be claimed

- Can: threshold tuning gives a robust precision / micro-F1 gain on held-out contracts. Rules plus a
  specialist model detect Third Party Beneficiary much better than the original model in CV. The
  pipeline is reproducible, and the old evaluation numbers reproduce.
- Cannot yet: that the hybrid beats TF-IDF alone (no transformer run, and the E* gain is not
  significant), that v2 risk matches expert judgement (in-sample), or anything about Source Code
  Escrow, Price Restrictions or Unlimited License on test (≤ 1 positive).

## 7. Next steps

1. Run `notebooks/QUAD_Hybrid_Colab.ipynb` on a T4 (Models B, D, rare-focal), then
   `build_hybrid.py --routing rebuilt` and `compare_models.py`.
2. Collect contract-level risk ratings (about 50 contracts) and a fresh clause-level set to calibrate
   and validate risk v2.
3. Recall-targeted thresholds for triage, plus threshold shrinkage for low-support categories.
4. Span extraction (QA head) and an Indemnification category with new labelled data.
