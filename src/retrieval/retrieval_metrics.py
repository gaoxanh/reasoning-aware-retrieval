"""Retrieval metrics, averaged over every query in the qrels.

A query with no results scores 0. Ties are ordered the way pytrec_eval, the
official scorer, orders them: higher score first, then larger doc ID first.
"""

import math

METRICS = ("ndcg@10", "recall@10", "recall@50", "recall@100", "mrr")


def evaluate_query(relevant, ranking):
    """relevant: {doc_id: grade}; ranking: iterable of (doc_id, score)."""
    gold = {d: g for d, g in relevant.items() if g > 0}
    by_id = sorted(ranking, key=lambda x: x[0], reverse=True)
    docs = [d for d, _ in sorted(by_id, key=lambda x: -x[1])]

    dcg = sum(gold.get(d, 0) / math.log2(i + 2)
              for i, d in enumerate(docs[:10]))
    ideal = sum(g / math.log2(i + 2)
                for i, g in enumerate(sorted(gold.values(), reverse=True)[:10]))
    first = next((i for i, d in enumerate(docs, 1) if d in gold), None)
    return {
        "ndcg@10": dcg / ideal,
        **{f"recall@{k}": len(gold.keys() & set(docs[:k])) / len(gold)
           for k in (10, 50, 100)},
        "mrr": 1 / first if first else 0.0,
    }


def evaluate(qrels, run):
    judged = {q: r for q, r in qrels.items() if any(g > 0 for g in r.values())}
    if not judged:
        raise ValueError("No relevance judgments found.")
    results = [evaluate_query(r, run.get(q, [])) for q, r in judged.items()]
    return {m: sum(r[m] for r in results) / len(results) for m in METRICS}
