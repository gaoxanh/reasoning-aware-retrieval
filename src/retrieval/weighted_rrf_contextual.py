
from pathlib import Path
from collections import defaultdict
import math
import json

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

BM25_RUN = ROOT / "results" / "bm25_contextual_biology_dev.run"
DENSE_RUN = ROOT / "results" / "dense_contextual_biology_dev.run"

QRELS_FILE = (
    ROOT / "reteco_data" / "track2_recor"
    / "biology" / "qrels_dev.txt"
)

OUTPUT_RUN = ROOT / "results" / "weighted_rrf_contextual_biology_dev.run"
OUTPUT_METRICS = ROOT / "results" / "weighted_rrf_contextual_biology_dev_metrics.json"

RRF_K = 60
TOP_K = 100

# BM25 weight; Dense weight = 1 - alpha
WEIGHTS = [0.05, 0.10, 0.15, 0.20, 0.25,
           0.30, 0.35, 0.40, 0.45, 0.50]


# ============================================================
# LOAD TREC RUN
# ============================================================

def load_run(path):
    run = defaultdict(list)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 6:
                continue

            qid = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])

            run[qid].append((rank, doc_id))

    for qid in run:
        run[qid].sort(key=lambda x: x[0])

    return dict(run)


# ============================================================
# LOAD QRELS
# ============================================================

def load_qrels(path):
    qrels = defaultdict(dict)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 4:
                continue

            qid, _, doc_id, rel = parts
            qrels[qid][doc_id] = int(rel)

    return dict(qrels)


# ============================================================
# WEIGHTED RECIPROCAL RANK FUSION
# ============================================================

def weighted_rrf(bm25_run, dense_run, alpha, k=60, top_k=100):

    fused_run = {}

    all_qids = set(bm25_run) | set(dense_run)

    for qid in all_qids:

        scores = defaultdict(float)

        # BM25 contribution
        for rank, doc_id in bm25_run.get(qid, []):
            scores[doc_id] += alpha / (k + rank)

        # Dense contribution
        dense_weight = 1.0 - alpha

        for rank, doc_id in dense_run.get(qid, []):
            scores[doc_id] += dense_weight / (k + rank)

        ranked_docs = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        fused_run[qid] = [
            (rank, doc_id, score)
            for rank, (doc_id, score) in enumerate(
                ranked_docs, start=1
            )
        ]

    return fused_run


# ============================================================
# EVALUATION METRICS
# ============================================================

def dcg(relevances, k):
    return sum(
        (2 ** rel - 1) / math.log2(i + 2)
        for i, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(retrieved_ids, relevant_dict, k=10):

    actual = [
        relevant_dict.get(doc_id, 0)
        for doc_id in retrieved_ids[:k]
    ]

    ideal = sorted(
        relevant_dict.values(),
        reverse=True
    )[:k]

    ideal_dcg = dcg(ideal, k)

    if ideal_dcg == 0:
        return 0.0

    return dcg(actual, k) / ideal_dcg


def recall_at_k(retrieved_ids, relevant_ids, k):

    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return len(retrieved & relevant) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):

    relevant = set(relevant_ids)

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def average_precision(retrieved_ids, relevant_ids):

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    hits = 0
    total = 0.0

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank

    return total / len(relevant)


def evaluate(qrels, run):

    results = {}

    for qid, relevant_dict in qrels.items():

        retrieved = run.get(qid, [])

        retrieved_ids = [
            doc_id for _, doc_id, _ in retrieved
        ]

        relevant_ids = [
            doc_id
            for doc_id, rel in relevant_dict.items()
            if rel > 0
        ]

        results[qid] = {
            "nDCG@10": ndcg_at_k(
                retrieved_ids, relevant_dict, 10
            ),
            "Recall@10": recall_at_k(
                retrieved_ids, relevant_ids, 10
            ),
            "Recall@100": recall_at_k(
                retrieved_ids, relevant_ids, 100
            ),
            "MRR": reciprocal_rank(
                retrieved_ids, relevant_ids
            ),
            "MAP": average_precision(
                retrieved_ids, relevant_ids
            )
        }

    metrics = {}

    for name in [
        "nDCG@10", "Recall@10",
        "Recall@100", "MRR", "MAP"
    ]:
        metrics[name] = sum(
            item[name] for item in results.values()
        ) / len(results)

    return metrics


# ============================================================
# SAVE TREC RUN
# ============================================================

def save_run(run, path):

    with open(path, "w", encoding="utf-8") as f:

        for qid, documents in run.items():

            for rank, doc_id, score in documents:
                f.write(
                    f"{qid} Q0 {doc_id} {rank} "
                    f"{score:.10f} WEIGHTED_RRF_CONTEXTUAL\n"
                )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("CONTEXTUAL WEIGHTED RRF EXPERIMENT")
    print("=" * 65)

    for path in [BM25_RUN, DENSE_RUN, QRELS_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    print("Loading BM25 contextual run...")
    bm25_run = load_run(BM25_RUN)

    print("Loading Dense contextual run...")
    dense_run = load_run(DENSE_RUN)

    print("Loading qrels...")
    qrels = load_qrels(QRELS_FILE)

    print("BM25 queries:", len(bm25_run))
    print("Dense queries:", len(dense_run))
    print("Qrels queries:", len(qrels))

    if set(bm25_run) != set(dense_run):
        raise ValueError("BM25 and Dense query IDs do not match.")

    if set(bm25_run) != set(qrels):
        raise ValueError("Run query IDs and qrels query IDs do not match.")

    experiments = []

    print("\n" + "=" * 65)
    print("WEIGHT SEARCH")
    print("=" * 65)

    for alpha in WEIGHTS:

        dense_weight = 1.0 - alpha

        fused = weighted_rrf(
            bm25_run,
            dense_run,
            alpha=alpha,
            k=RRF_K,
            top_k=TOP_K
        )

        metrics = evaluate(qrels, fused)

        result = {
            "bm25_weight": alpha,
            "dense_weight": dense_weight,
            **metrics
        }

        experiments.append(result)

        print(
            f"\nBM25={alpha:.2f} | Dense={dense_weight:.2f}"
        )

        for name, value in metrics.items():
            print(f"{name:15s}: {value:.4f}")

    # Select best configuration by nDCG@10
    best = max(
        experiments,
        key=lambda x: x["nDCG@10"]
    )

    best_alpha = best["bm25_weight"]

    best_run = weighted_rrf(
        bm25_run,
        dense_run,
        alpha=best_alpha,
        k=RRF_K,
        top_k=TOP_K
    )

    save_run(best_run, OUTPUT_RUN)

    output = {
        "domain": "biology",
        "experiment": "contextual_weighted_rrf",
        "rrf_k": RRF_K,
        "top_k": TOP_K,
        "selection_metric": "nDCG@10",
        "best_result": best,
        "all_experiments": experiments
    }

    with open(OUTPUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("\n" + "=" * 65)
    print("BEST CONFIGURATION")
    print("=" * 65)

    print(
        f"BM25 weight : {best_alpha:.2f}"
    )
    print(
        f"Dense weight: {1.0 - best_alpha:.2f}"
    )

    for name in [
        "nDCG@10", "Recall@10",
        "Recall@100", "MRR", "MAP"
    ]:
        print(f"{name:15s}: {best[name]:.4f}")

    print("\nSaved best run:", OUTPUT_RUN)
    print("Saved metrics:", OUTPUT_METRICS)
    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
