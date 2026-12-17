"""Stage 6: compare risk scorers against the advisor's 32 scored items.

Reproduces the two original scorers first (to prove the harness matches the team's
published numbers), then scores risk v2. v2 is IN-SAMPLE on these items because its
rules were written from the advisor's notes on them.

    python scripts/validate_risk.py --sheet ../repo/notebooks/advisor_ranking_sheet.csv --data data

The two legacy scorers below are re-implementations of the team's Task 3 notebook logic,
kept only as a comparison baseline (see docs/AUDIT.md on permissions).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import extract_annotations, load_contracts  # noqa: E402
from quad_hybrid.risk import infer_contract_type, score_clause  # noqa: E402

LEVELS = ["Low", "Medium", "High"]

# ---------------------------------------------------------------- legacy scorers (baseline only)
_W = {"uncapped_liability": 90, "cap_without_amount": 55, "cap_with_amount": 15, "one_way_termination": 70,
      "mutual_termination": 25, "renewal_no_notice_window": 70, "renewal_with_notice": 25, "ip_assignment": 50,
      "change_of_control": 50, "non_compete": 55, "most_favored_nation": 50, "audit_rights": 20,
      "governing_law": 10, "missing_priority_clause": 55}
_MONEY = re.compile(r"\$|dollars|usd|fees? (paid|payable)|amounts? paid|\d[\d,]*\s*(million|thousand)", re.I)
_MUT = re.compile(r"\b(either party|both parties|each party|any party)\b", re.I)


def legacy_text_rules(cat, text, cats):
    if text is None:
        sig = "missing_priority_clause"
    elif cat == "Uncapped Liability":
        sig = "uncapped_liability"
    elif cat == "Cap On Liability":
        sig = "cap_with_amount" if _MONEY.search(text) else "cap_without_amount"
    elif cat == "Termination For Convenience":
        sig = "mutual_termination" if _MUT.search(text) else "one_way_termination"
    elif cat in ("Renewal Term", "Notice Period To Terminate Renewal"):
        if not re.search(r"automatic|auto-renew|shall renew|will renew|successive", text, re.I):
            sig = "renewal_with_notice"
        else:
            sig = "renewal_with_notice" if "Notice Period To Terminate Renewal" in cats else "renewal_no_notice_window"
    else:
        sig = {"Ip Ownership Assignment": "ip_assignment", "Change Of Control": "change_of_control",
               "Non-Compete": "non_compete", "Most Favored Nation": "most_favored_nation",
               "Audit Rights": "audit_rights", "Governing Law": "governing_law"}.get(cat, "governing_law")
    s = _W[sig]
    lv = "High" if sig == "uncapped_liability" or s >= 65 else "Medium" if s >= 35 else "Low"
    return s, lv


_RC = {"weights": {"Uncapped Liability": 35, "Non-Compete": 25, "Exclusivity": 15, "Anti-Assignment": 10,
                   "Termination For Convenience": 15, "Ip Ownership Assignment": 20, "Minimum Commitment": 15,
                   "Liquidated Damages": 20},
       "overrides": {"Uncapped Liability": 85, "Non-Compete": 75},
       "required": {"Governing Law": 10, "Cap On Liability": 25, "Termination For Convenience": 10, "Audit Rights": 5}}


def legacy_risk_config(cat, text, cats):
    s = _RC["required"].get(cat, 0) if text is None else max(_RC["weights"].get(cat, 0), _RC["overrides"].get(cat, 0))
    return s, "High" if s >= 70 else "Medium" if s >= 35 else "Low"


# ---------------------------------------------------------------- metrics
def report(adv_score, sys_score, sys_level, seed=0):
    adv_level = pd.cut(adv_score, [0, 2, 3, 5], labels=LEVELS).astype(str)
    rho = spearmanr(adv_score, sys_score).statistic
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(2000):
        ix = rng.integers(0, len(adv_score), len(adv_score))
        if len(set(np.asarray(sys_score)[ix])) > 1:
            boots.append(spearmanr(np.asarray(adv_score)[ix], np.asarray(sys_score)[ix]).statistic)
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    enc = {l: i for i, l in enumerate(LEVELS)}
    a = [enc[x] for x in adv_level]
    b = [enc[x] for x in sys_level]
    high = np.asarray(adv_level) == "High"
    return {"spearman": round(float(rho), 2), "spearman_ci": [round(float(lo), 2), round(float(hi), 2)],
            "level_agreement": round(float(np.mean(np.asarray(a) == np.asarray(b))), 2),
            "weighted_kappa": round(float(cohen_kappa_score(a, b, weights="quadratic")), 2),
            "high_recall": f"{int(((np.asarray(sys_level) == 'High') & high).sum())}/{int(high.sum())}",
            "levels_low_med_high": [int((np.asarray(sys_level) == l).sum()) for l in LEVELS]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="artifacts/metrics")
    args = ap.parse_args()
    sheet = pd.read_csv(args.sheet)
    contracts = {c["title"]: c for c in load_contracts(args.data)}

    def cats_of(cid):
        return {a["category"] for a in extract_annotations(contracts[cid])}

    rows = []
    for r in sheet.itertuples():
        text = None if str(r.excerpt).startswith("[Contract has NO") else r.excerpt
        cats = cats_of(r.contract_id)
        ctype = infer_contract_type(r.contract_id)
        v2 = score_clause(r.category, text, ctype, cats)
        rows.append({"item_id": r.item_id, "category": r.category, "contract_type": ctype,
                     "advisor": r.advisor_score_1to5,
                     "legacy_text": legacy_text_rules(r.category, text, cats),
                     "legacy_cfg": legacy_risk_config(r.category, text, cats),
                     "v2": (v2.score, v2.level), "v2_reasons": " | ".join(v2.reasons)})
    df = pd.DataFrame(rows)
    res = {}
    for name in ("legacy_text", "legacy_cfg", "v2"):
        res[name] = report(df.advisor, df[name].str[0], df[name].str[1])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.assign(**{f"{k}_score": df[k].str[0] for k in ("legacy_text", "legacy_cfg", "v2")},
              **{f"{k}_level": df[k].str[1] for k in ("legacy_text", "legacy_cfg", "v2")}) \
      .drop(columns=["legacy_text", "legacy_cfg", "v2"]).to_csv(Path(args.out) / "risk_v2_items.csv", index=False)
    (Path(args.out) / "risk_validation.json").write_text(json.dumps(res, indent=2))
    print(pd.DataFrame(res).T.to_string())


if __name__ == "__main__":
    main()
