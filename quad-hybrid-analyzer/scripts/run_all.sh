#!/usr/bin/env bash
# CPU stages of the pipeline. GPU stages (DistilRoBERTa) run in notebooks/QUAD_Hybrid_Colab.ipynb.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_tfidf.py
python scripts/rare_clause_experiment.py
python scripts/build_hybrid.py --routing historical
python scripts/compare_models.py
python scripts/evaluate_evidence.py
python scripts/triage_test_contracts.py
if [ -f advisor_ranking_sheet.csv ]; then python scripts/validate_risk.py --sheet advisor_ranking_sheet.csv; fi
