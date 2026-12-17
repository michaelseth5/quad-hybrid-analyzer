"""Stage 9: run the full engine on the 51 held-out test contracts (team split, never the official
test.json, which overlaps the training split) and summarise contract-level triage.

There are no contract-level risk labels, so this checks behaviour (level spread, drivers, review
flags, latency), not accuracy.

    python scripts/triage_test_contracts.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import load_contracts, prepare_dataset  # noqa: E402
from quad_hybrid.engine import HybridAnalyzer  # noqa: E402


def main(A=Path("artifacts")):
    ds = prepare_dataset("data", A / "passages.pkl")
    contracts = {c["title"]: c["paragraphs"][0]["context"] for c in load_contracts("data")}
    eng = HybridAnalyzer.from_dir(A, load_transformer=False)
    rows, drivers, secs = [], Counter(), []
    for cid in sorted(ds.split.test):
        t0 = time.perf_counter()
        rep = eng.analyze(contracts[cid], title=cid)
        secs.append(time.perf_counter() - t0)
        drivers.update(d["category"] for d in rep["risk"]["drivers"] if d["level"] != "Low")
        gold = set(ds.contract_labels.columns[ds.contract_labels.loc[cid] == 1])
        found = set(rep["summary"]["present"]) | set(rep["summary"]["possible"])
        rows.append({"contract_id": cid, "type": rep["contract_type"], "risk_score": rep["risk"]["score"],
                     "risk_level": rep["risk"]["level"], "n_present": len(rep["summary"]["present"]),
                     "n_possible": len(rep["summary"]["possible"]), "n_review_flags": len(rep["risk"]["review_flags"]),
                     "gold_clause_recall": round(len(gold & found) / max(1, len(gold)), 3),
                     "top_driver": rep["risk"]["drivers"][0]["category"] if rep["risk"]["drivers"] else ""})
    df = pd.DataFrame(rows).sort_values("risk_score", ascending=False)
    df.to_csv(A / "metrics" / "test_contract_triage.csv", index=False)
    out = {"contracts": len(df), "risk_levels": df.risk_level.value_counts().to_dict(),
           "contract_types": df.type.value_counts().to_dict(),
           "mean_gold_clause_recall_present_or_possible": round(df.gold_clause_recall.mean(), 3),
           "most_common_medium_high_drivers": drivers.most_common(8),
           "seconds_per_contract_mean": round(sum(secs) / len(secs), 2), "seconds_per_contract_max": round(max(secs), 2)}
    (A / "metrics" / "test_triage_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
