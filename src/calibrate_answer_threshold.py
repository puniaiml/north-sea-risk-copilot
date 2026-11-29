"""Choose the BM25 score below which the app says "no guidance found".

Uses the marked benchmark: a query is answerable when at least one pool document was marked relevant. For each
query the best BM25 score over the core corpus is computed, and the threshold that best separates answerable from
unanswerable queries (balanced accuracy) is written to data/benchmark/answer_threshold.json.

Usage:
    python src/calibrate_answer_threshold.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer
import config as cfg
import copilot
import retrieval


def calibrate(R, queries, pool):
    """Return the result dict for the given queries DataFrame and marked pool DataFrame."""
    answerable = set(pool.loc[pool["relevant"] == 1, "qid"])
    scored = [(q.qid, answer.top_score(R, q.query), q.qid in answerable) for q in queries.itertuples()]
    pos = np.array([s for _, s, a in scored if a])
    neg = np.array([s for _, s, a in scored if not a])
    if not len(pos) or not len(neg):
        raise SystemExit("Need both answerable and unanswerable queries to calibrate.")
    best = max(sorted(set(np.round([s for _, s, _ in scored], 3))), key=lambda t: ((pos >= t).mean() + (neg < t).mean()) / 2)
    return dict(min_score=float(best), balanced_accuracy=float(((pos >= best).mean() + (neg < best).mean()) / 2),
                answerable=len(pos), unanswerable=len(neg), answerable_median=float(np.median(pos)),
                unanswerable_median=float(np.median(neg)))


def main():
    """Calibrate on the repository's benchmark files and write the threshold."""
    R, _ = copilot.core_retriever(retrieval.load_chunks(), None, None)
    res = calibrate(R, pd.read_csv(cfg.QUERIES_PATH), pd.read_csv(cfg.POOL_PATH))
    with open(cfg.ANSWER_THRESHOLD_PATH, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print("Saved", cfg.ANSWER_THRESHOLD_PATH)


if __name__ == "__main__":
    main()
