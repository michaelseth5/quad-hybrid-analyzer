"""Stage 8: span-level evidence check + Model D TF-IDF equivalence check.

1. Evidence: passage classification says WHERE a clause probably is, not the exact span
   (limitation #10). For every correctly flagged test passage, we pick one sentence with the
   TF-IDF category model and check whether it overlaps a gold CUAD span of that category.
   Baseline: a random sentence from the same passage.

2. Model D, TF-IDF half: retrain TF-IDF on only the 30 routed labels and compare its
   probabilities with the 41-label model's masked columns.

    python scripts/evaluate_evidence.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quad_hybrid.data import multi_hot, prepare_dataset  # noqa: E402
from quad_hybrid.labels import LABEL_TO_ID, LABELS  # noqa: E402
from quad_hybrid.models.rare import split_sentences  # noqa: E402
from quad_hybrid.models.tfidf import TfidfClauseModel  # noqa: E402
from quad_hybrid.routing import HISTORICAL_ROUTES, TFIDF  # noqa: E402


def main(A=Path("artifacts")):
    ds = prepare_dataset("data", A / "passages.pkl")
    te = ds.frame("test")
    P = np.load(A / "probs" / "tfidf_test.npy")
    thr = json.loads((A / "hybrid" / "thresholds.json").read_text())
    tf = TfidfClauseModel.load(A / "tfidf_41.joblib")
    rng = np.random.default_rng(0)
    hit = rnd = n = 0
    per = {}
    for i, row in te.iterrows():
        for lab in row["labels"]:
            j = LABEL_TO_ID[lab]
            if P[i, j] < thr[lab]:
                continue
            sents = split_sentences(row["chunk_text"])
            gold = [(s["start"] - row["chunk_start"], s["end"] - row["chunk_start"]) for s in row["spans"] if s["category"] == lab]

            def overlaps(k):
                s, e, _ = sents[k]
                return any(min(e, ge) > max(s, gs) for gs, ge in gold)
            best = int(np.argmax(tf.sentence_scores([x for _, _, x in sents], lab)))
            h, r = overlaps(best), overlaps(int(rng.integers(len(sents))))
            hit, rnd, n = hit + h, rnd + r, n + 1
            per.setdefault(lab, [0, 0])
            per[lab][0] += h
            per[lab][1] += 1
    evidence = {"true_positive_passages": n, "top_sentence_hits_gold_span": round(hit / n, 3),
                "random_sentence_baseline": round(rnd / n, 3),
                "worst_categories": sorted(((round(a / b, 2), l, b) for l, (a, b) in per.items() if b >= 5))[:6]}

    tr = ds.frame("train")
    labs30 = [l for l in LABELS if HISTORICAL_ROUTES[l] == TFIDF]
    cols = [LABEL_TO_ID[l] for l in labs30]
    m30 = TfidfClauseModel(labels=labs30, n_jobs=2).fit(tr["chunk_text"], multi_hot(tr["labels"])[:, cols])
    diff = float(np.abs(m30.predict_proba(te["chunk_text"]) - P[:, cols]).max())
    out = {"evidence": evidence, "model_D_tfidf30_vs_masked41_max_abs_prob_diff": diff}
    (A / "metrics" / "evidence_and_D_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
