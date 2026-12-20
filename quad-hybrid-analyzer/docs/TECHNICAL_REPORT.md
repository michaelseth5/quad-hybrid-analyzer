# QUAD Hybrid Analyzer: technical report (stage 1)

Michael Seth Katongole · extends *Explainable Contract Risk Triage with CUAD* (Accenture × Break Through Tech AI Studio, Cornell Tech, Fall 2026)

**Status, 2026-12-20.** Stage 1 is complete. All models A-E were trained and scored in one
end-to-end Colab run (T4 GPU, 2026-12-17, `notebooks/QUAD_Hybrid_Colab.ipynb`). Every number
below comes from a file in `artifacts/metrics/` produced by the scripts in this repository. None
are estimated or carried over unless labelled "historical". Sections 4.1, 4.4 and 4.5 use the Colab
run. The 4.2 CV table and the 4.6 CPU timings come from the earlier 2-core CPU run and are labelled.
The rare detector's numbers move slightly between the two runs (scikit-learn version), so small
differences between sections are expected.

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
| A0 TF-IDF, flat 0.5 (historical protocol) | 0.485 | 0.504 [0.453, 0.570] | 0.597 | 692 / 223 | 0.882 |
| A TF-IDF, tuned thresholds | 0.570* | 0.518 [0.478, 0.582] | 0.640 | 347 / 314 | 0.803 |
| B DistilRoBERTa 41 | 0.538* | 0.487 [0.450, 0.541] | 0.643 | 317 / 324 | 0.790 |
| C Hybrid 30/7 (A + B) | 0.573* | 0.524 [0.482, 0.584] | 0.649 | 341 / 304 | 0.811 |
| D Specialized 30 + 7-head DistilRoBERTa | 0.576* | 0.524 [0.484, 0.582] | **0.665** | **312 / 297** | 0.814 |
| E Hybrid 30/7 + rare 4 | 0.588* | **0.556** [0.511, 0.604] | 0.650 | 350 / 299 | 0.816 |
| E* TF-IDF (37) + rare 4, no transformer | 0.584* | 0.550 [0.507, 0.596] | 0.640 | 356 / 309 | 0.808 |

\* In-sample: thresholds were tuned on the same validation set. Only test numbers count.
Test macro-F1 averages 40 categories (Source Code Escrow has no test positives).

Paired contract bootstrap on test macro-F1, each model minus A (P = share of resamples where it wins):

| Comparison | Δ macro-F1 [95% CI] | P(better) |
|---|---|---|
| A − A0 (threshold tuning) | +0.014 [−0.011, +0.043] | 85% |
| B − A (transformer alone) | −0.031 [−0.070, +0.005] | 4% |
| C − A (30/7 routing) | +0.006 [−0.008, +0.019] | 77% |
| D − A (7-head specialist) | +0.006 [−0.005, +0.019] | 84% |
| E* − A (rare detector, no transformer) | +0.032 [−0.007, +0.059] | 91% |
| E − A (full hybrid) | +0.038 [−0.007, +0.067] | 91% |

What this shows:
- **No model beats tuned TF-IDF at 95%.** Every interval includes zero.
- **DistilRoBERTa alone is worse than TF-IDF** on held-out contracts (it loses in 96% of
  resamples), even after the training fixes. Those fixes did help: at the shared 0.5 threshold its
  validation macro-F1 rose from the team's historical 0.370 to 0.431 (best epoch 5 of 6).
- **Almost all of the hybrid's gain comes from the rare detector, not the transformer.** E* (no
  transformer) gets +0.032 and E gets +0.038. The transformer routes add about 0.006 macro-F1.
- D has the best passage micro-F1 (0.665) and the fewest errors (609 vs 661 for A), so the
  7-head specialist does sharpen the frequent date / party / name categories. The effect is small.
- `compare_models.py` scores C, D and E with the historical 30/7/4 routes, for comparability with
  the team's results. `build_hybrid.py --routing rebuilt` separately re-derived the engine's live
  routes from validation, with a contract-bootstrap guard.

**Recommendation.** Ship E* (TF-IDF + rare detector) as the default. It runs on CPU, is fully
explainable, and gets within 0.006 macro-F1 of the full hybrid. Keep the transformer path as an
optional upgrade for deployments with a GPU. Revisit with more labelled data or a stronger encoder.

Threshold tuning's robust gain is precision: micro-F1 rises from 0.597 to 0.640 and false positives
halve. The cost is contract-level recall, which drops from 0.88 to 0.80. For triage, where a missed
clause costs more than an extra flag, that trade should be a product decision. `thresholds.py` can
target recall instead of F1.

Tuned thresholds hurt some low-support categories on test (Liquidated Damages, Affiliate
License-Licensor, Non-Disparagement drop to 0). That is overfitting to 3-8 validation positives.
Next step: raise `min_support` or shrink per-category thresholds toward the global one.

### 4.2 Unresolved categories (rare detector)

Grouped 5-fold CV, 459 train+validation contracts, out-of-fold (CPU run):

| Category (CV positives) | TF-IDF AP / F1* | Rules ∪ specialist LR AP / F1* | Contract recall |
|---|---|---|---|
| Most Favored Nation (31) | 0.16 / 0.26 | 0.19 / 0.35 | 0.32 → 0.56 |
| Price Restrictions (23) | 0.18 / 0.25 | 0.12 / 0.25 | 0.14 → 0.36 |
| Third Party Beneficiary (37) | 0.27 / 0.39 | **0.51 / 0.67** | 0.28 → 0.72 |
| Unlimited License (24) | 0.16 / 0.22 | 0.31 / 0.52 | 0.13 → 0.50 |

\* F1 at the out-of-fold-optimal threshold (optimistic). Also compared: span retrieval (TF-IDF kNN
against gold spans, mean AP 0.09), specialist LR alone (0.22), rules alone (0.22), and two other
combinations. Locked choice: rules ∪ specialist LR (best mean AP 0.28). The Colab rerun picked the
same approach (mean AP 0.278 vs 0.171 for TF-IDF; Third Party Beneficiary AP 0.50, F1* 0.68).

Caveats:
- The rules were written from **training-split** spans. On the 51 clean validation contracts they
  score F1 0.60 (Third Party Beneficiary), 0.36 (MFN), 0 (Price Restrictions), 0 (Unlimited).
- Locked test result (scored once): MFN 3/4 found, Third Party Beneficiary 3/4, Price Restrictions
  1/1 with 5 false positives, Unlimited 1/1. With 1-4 positives these are anecdotes, not estimates.
- **GPU alternatives tried on Colab, neither adopted:**
  - DistilRoBERTa, 4 rare labels, focal loss: best validation macro-F1 0.32 (epoch 4, tuned
    in-sample on 2-6 positives per label), mean AP 0.44. Training loss fell to 0.0001 by epoch 5,
    a sign of memorising a handful of positives. Early-stopped after epoch 6. Not routed.
  - Sentence-embedding retrieval (all-MiniLM-L6-v2 against gold training spans): validation AP
    0.008 (MFN), 0.003 (Price Restrictions), 0.095 (Third Party Beneficiary), 0.027 (Unlimited).
    Generic sentence embeddings do not separate these clauses from ordinary contract language.
- Not tried: Legal-BERT / DeBERTa fine-tuning. Weak supervision and new expert-labelled examples
  are the recommended next steps.

All four categories stay `experimental` in the output. They are surfaced as "possible" for review,
never as confident findings or confident absences.

### 4.3 Model D, TF-IDF half

Retraining TF-IDF on only its 30 routed labels gives probabilities identical to the masked 41-label
model (max difference 3e-8). One-vs-rest logistic regression trains each label independently, and
the vocabulary is fit on the same text. Reducing heads cannot help TF-IDF. Only the transformer half
of Model D can differ, because its encoder is shared across heads.

### 4.4 Evidence

On correctly flagged test passages (563), the single sentence chosen by the TF-IDF category model
overlaps a gold CUAD span **85.6%** of the time, against 14.6% for a random sentence from the same
passage. Weakest: Document Name (52%), Post-Termination Services (55%), Insurance (57%).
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
v2 rates 40 High, 10 Medium, 1 Low, with or without the transformer. That spread is no more
useful. The main drivers are the missing-cap penalty and Uncapped Liability, which scores High
whenever detected, including on false positives. Clause coverage behind the scores is good: 89.6%
of gold clauses per contract are flagged present or possible. Runtime is 0.65 s per contract on 2
CPU cores without the transformer (4.0 s worst case), and 1.02 s on Colab with it (6.9 s worst case). **The
contract-level cut-offs cannot be calibrated without contract-level expert labels**, and they were
deliberately not tuned on the test set. The score still ranks contracts, but the High/Medium/Low
labels should not be shown to users until calibrated.

### 4.6 Efficiency

| CPU run (2 cores, no GPU) | Value |
|---|---|
| TF-IDF fit (11,500 passages) | 11.5 s |
| TF-IDF inference | 0.35-0.41 ms / passage; 19.5 ms for a 52-passage contract |
| Rare detector inference | 117 ms for the same contract |
| Full engine (incl. evidence + risk) | 0.65 s / contract mean |
| Model size | TF-IDF 9.7 MB, rare detector 10.0 MB |
| Peak RSS (comparison script) | 271 MB |
| **DistilRoBERTa (Colab T4)** | |
| Parameters | 82.1M (41 heads), 82.1M (7 heads) |
| Training | about 3 min per epoch, 6 epochs |
| Inference | 4.4-5.2 ms / passage on GPU, about 12x TF-IDF on CPU |
| Peak RSS (comparison script, with transformer) | 2.3 GB |

The transformer buys about 0.006 test macro-F1 (E vs E*) for a GPU, ~12x latency and ~9x memory.

## 5. Fixes to the ten known limitations

| # | Limitation | Status |
|---|---|---|
| 1 | 2 epochs | Fixed: 6 epochs, warmup, early stopping. Val macro-F1 at 0.5: 0.370 → 0.431 |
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
  specialist model detect Third Party Beneficiary much better than the original model in CV. A
  properly trained DistilRoBERTa is still weaker than tuned TF-IDF on this data. Most of the
  hybrid's gain comes from the rare detector, not the transformer. The pipeline is reproducible,
  and the old evaluation numbers reproduce.
- Cannot: that any hybrid beats tuned TF-IDF at 95% confidence (best: E, +0.038, P = 91%), that v2
  risk matches expert judgement (in-sample), or anything about Source Code Escrow, Price
  Restrictions or Unlimited License on test (≤ 1 positive).

## 7. Next steps

1. Default to E* (CPU, no transformer). Keep the transformer as an optional GPU path.
2. Collect contract-level risk ratings (about 50 contracts) and a fresh clause-level set to calibrate
   and validate risk v2.
3. Recall-targeted thresholds for triage, plus threshold shrinkage for low-support categories.
4. Span extraction (QA head) and an Indemnification category with new labelled data.
5. If revisiting transformers: Legal-BERT or DeBERTa-v3, and a larger test set (51 contracts gives
   wide intervals; a 0.04 macro-F1 gain is not detectable at 95%).
