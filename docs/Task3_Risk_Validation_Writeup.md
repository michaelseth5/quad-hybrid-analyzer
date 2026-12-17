## 📈 Risk-Scoring Validation (Task #3)

**Owners:** Sameeksha Mehrotra, Aditi Kamath
**Notebook:** `notebooks/Task3_Risk_Validation.ipynb`
**Results:** `results/` (`risk_scorer_comparison.csv`, `risk_validation_results.csv`, `risk_sensitivity_analysis.csv`, `risk_disagreements.csv`)
**Reference scores:** 1–5 risk rankings from our Challenge Advisor, Adarsh Ravikumar (Accenture), on 32 items (`notebooks/advisor_ranking_sheet.csv`)

### Goal
CUAD labels which clauses appear in a contract but not how risky they are. To check whether our risk scores are reasonable, we compared them with independent 1–5 risk rankings from our Challenge Advisor, as defined in the project success criteria (Spearman correlation and Low/Medium/High agreement), and tested whether the Medium/High boundary is stable.

### Validation set
- **32 items** drawn from the 51 contracts in the team's held-out test split (contract-level 80/10/10 split, seed 42), so none come from contracts the classifier trained on.
- **28 human-annotated clause excerpts** from the advisor's priority categories: Cap On Liability, Uncapped Liability, Termination For Convenience, Renewal Term, Notice Period To Terminate Renewal, Ip Ownership Assignment, Change Of Control, Non-Compete, Audit Rights, Governing Law. At most 2 items per contract.
- **4 "missing clause" items** (contract has no Cap On Liability or Ip Ownership Assignment clause).
- We used the human-annotated CUAD clause text rather than the classifier's predictions, so this measures the **risk rules on their own**, separate from classifier errors.
- The advisor scored each item 1–5 and added notes on every item he rated 3 or higher. Mapping to levels: **1–2 = Low, 3 = Medium, 4–5 = High**, which the advisor confirmed.
- **Advisor's distribution:** 13 Low, 4 Medium, 15 High.

### Scorers compared
| Scorer | How it works |
|---|---|
| **Team `RISK_CONFIG`** (Naavya & Yutika) | Points by clause category only (e.g. Uncapped Liability → 85, Non-Compete → 75, missing Cap On Liability → 25). Does not read the clause text. Low < 35 ≤ Medium < 70 ≤ High. |
| **Text-aware rules** (Task #3) | Built from the advisor's stated red flags in the project FAQ; also reads the clause text: liability cap with vs. without a monetary amount, one-way vs. mutual termination, automatic vs. optional renewal, renewal with vs. without a notice window. Missing priority clause = Medium. Uncapped liability = automatic High. Low < 35 ≤ Medium < 65 ≤ High. |

### Results

**Agreement with the advisor (32 items)**

| Metric | Text-aware rules | Team `RISK_CONFIG` |
|---|---|---|
| Spearman ρ (95% bootstrap CI) | **0.50** (0.21 – 0.71) | 0.37 (0.06 – 0.64) |
| Same level as advisor | 34% | 53% |
| Weighted kappa (quadratic) | 0.20 | 0.24 |
| High-risk recall (advisor-High items rated High) | 1 / 15 (7%) | 4 / 15 (27%) |
| Items per level (Low / Medium / High) | 13 / 16 / 3 | 27 / 0 / 5 |

**Advisor level (rows) vs. system level (columns)**

| Text-aware rules | Low | Medium | High |
|---|---|---|---|
| Advisor Low (13) | 8 | 5 | 0 |
| Advisor Medium (4) | 0 | 2 | 2 |
| Advisor High (15) | 5 | 9 | 1 |

| Team `RISK_CONFIG` | Low | Medium | High |
|---|---|---|---|
| Advisor Low (13) | 13 | 0 | 0 |
| Advisor Medium (4) | 3 | 0 | 1 |
| Advisor High (15) | 11 | 0 | 4 |

**Finding 1: The text-aware rules rank clauses best.** ρ = 0.50, with a confidence interval that stays above zero: they put clauses in roughly the same order as the advisor. The team scorer's ρ of 0.37 is lower, and its interval comes close to zero.

**Finding 2: Both scorers miss most clauses the advisor rates High.** The text-aware rules put 9 of the 15 advisor-High items at Medium, mostly scores of 50–55, just under the High cutoff of 65. The team scorer rates 11 of the 15 as Low; the only High-risk clauses it catches are Non-Compete and Uncapped Liability, because those are the only categories it can score as High.

**Finding 3: The team scorer's higher level agreement (53%) is misleading.** It comes mostly from rating 27 of 32 items Low, which happens to match the advisor's 13 Low items. It never assigns Medium, so it can't distinguish clauses that need a closer look.

### Sensitivity analysis
We moved the High cutoff and changed each weight by ±20%, counting how many of the 32 items change level.

| Change | Text-aware rules | Team `RISK_CONFIG` |
|---|---|---|
| High cutoff anywhere from 60 to 70 | 0 items change | 0 items change |
| High cutoff lowered to 55 / 50 | 10 / 16 items change | n/a (tested 55–85) |
| High cutoff raised to 75–85 | 1 item changes | 3 items change (at 80–85) |
| Single weight ±20% (most sensitive) | 4 items (missing-clause penalty ×1.2) | 3 items (Non-Compete override ×0.8) |

**Finding 4: The levels are stable, but the High cutoff for the text-aware rules is set too high.** No item changes level anywhere between 60 and 70. However, lowering the cutoff to 55 raises high-risk recall from 1/15 to 8/15 and gives the best agreement (kappa 0.33, 53% same level); at 50, recall rises to 10/15 (kappa 0.26, 56% same level). Because this cutoff would be chosen using these same 32 items, it should be confirmed on new advisor-scored clauses before being adopted.

### Error analysis
There are 21 disagreements (different level, or a 2+ point gap on the 1–5 scale). Each one's likely cause, alongside the advisor's notes, is in `results/risk_disagreements.csv`. They fall into these groups:

| Cause | Items | What happened |
|---|---|---|
| **Scored just under the High cutoff** | R02, R12, R15, R19, R21 | Non-compete and change-of-control clauses scored 50–55 (Medium); advisor rated 4–5. The rule doesn't reflect breadth, e.g. "worldwide, two-year" restrictions, or change of control ending licenses that would otherwise survive. |
| **Missing clauses depend on contract type** | R13, R17, R20, R22 | A flat Medium for any missing clause. Advisor: no IP assignment in a *consulting* agreement → 5, but in a *trademark license* → 2 ("retaining ownership… may be intentional"); no liability cap → 5. |
| **Renewal: "has a notice window" isn't enough** | R07, R08, R10 | Rule rated these Low because a notice period exists. Advisor rated all 4: 5-year automatic renewals, a contradictory notice period ("sixty 90 days"), and a 6-month notice window that's easy to miss. |
| **Mutual termination can still be risky** | R29, R31 | Rule assumed "either party may terminate" is low risk. Advisor rated 4: a 5-year deal that either side can exit on 30 days' notice, or at any time with no minimum notice, threatens continuity. |
| **Routine clauses over-flagged** | R04, R05, R28, R32 | Scored Medium by category alone; advisor rated 1–2 (e.g. IP assignment inside an IP agreement, a standard mutual liability cap). |
| **Rule too strong** | R11, R30 | One-way termination of a single sales channel (advisor 3, rule High); uncapped exceptions for fraud and gross negligence, which the advisor called "generally targeted to serious breaches" (3, rule High). |
| **CUAD label vs. actual risk** | R01 | Labeled Cap On Liability, but the risk is a 6-month time limit on bringing claims. Advisor rated 4; no rule covers it. |

Rule errors found and fixed during development:
- **Renewal rule fired on clauses that weren't automatic renewals.** The first version treated every Renewal Term clause as an automatic renewal, so optional renewals (R09, "The Parties may negotiate for an extension…"; R24, "LeadersOnline shall have the option…") were scored High. The rule now requires automatic-renewal wording first. The advisor rated both 1–2, confirming the fix.

### Pipeline issues found during validation
Reported on Issue #19:
1. **Data leakage in the end-to-end run.** The pipeline notebook evaluated on the official CUAD `test.json` (102 contracts), but 83 of those are in our training split because the team re-split all 510 contracts. End-to-end results should use the 51 team test-split contracts.
2. **All 102 contracts were scored Medium.** Causes: a second, separate scorer inside `contract_pipeline.py`; category names that don't exist in CUAD (`"IP Ownership Assignment"`, `"Indemnification"`, `"Auto-Renewal"`); a missing-cap penalty that puts nearly every contract at Medium; and inference at a 0.5 threshold with 256-token windows instead of the trained 512-token model and its calibrated per-category thresholds.
3. **The classifier rarely detects Uncapped Liability**, one of only two categories the team scorer can rate High (precision 0 at the 0.475 threshold on validation). In the end-to-end pipeline, High ratings will mostly come from Non-Compete unless detection improves.

### Limitations
- **Small sample, one reviewer:** 32 items scored by a single expert. Confidence intervals are wide (e.g. ρ = 0.50 could plausibly be anywhere from 0.21 to 0.71).
- **No Indemnification category in CUAD**, even though the advisor named it as a top risk.
- **Clause-level only:** validation uses human-annotated clause text, so it shows how well the risk rules work, not the full pipeline. End-to-end contract-level results are pending the pipeline fixes above.
- **Excerpts lack context:** the advisor noted that some excerpts were incomplete (R23) or referred to sections not shown (R26), which limits any scorer that reads only the clause.
- **Keyword rules:** patterns like "either party" (mutual) or a dollar sign (cap amount) can misread unusual wording.

### Recommendations
1. **Adopt one official scorer** in the pipeline, using CUAD's exact category names; the text-aware rules rank clauses better and are a stronger starting point than category-only scoring.
2. **Score missing clauses by contract type**, per the advisor: e.g. a missing IP assignment is High for consulting or development agreements, but Low for trademark licenses. CUAD titles include the agreement type.
3. **Add rules the advisor's notes point to:** long renewal terms (e.g. 5+ years), long or contradictory notice periods, short termination notice in long deals (even when mutual), the breadth of non-competes (worldwide, multi-year), and short time limits on claims.
4. **Soften rules that over-flag:** routine IP assignment inside IP agreements, and uncapped exceptions limited to fraud, gross negligence or confidentiality.
5. **Lower the High cutoff (e.g. 55)** and confirm it on a fresh set of advisor-scored clauses.
6. **Re-run the end-to-end pipeline** on the team test split with calibrated thresholds, and report contract-level triage results separately.

### Acknowledgements
Thank you to Adarsh Ravikumar (Accenture) for scoring the validation set and for his notes, especially the point that missing clauses must be judged by agreement type.
