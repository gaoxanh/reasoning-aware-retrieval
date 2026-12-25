
"""
Contextual BM25 Retrieval Evaluation - Biology Dev

Metrics:
- nDCG@10
- Recall@10
- Recall@100
- MRR
- MAP

Macro-average over all query IDs in qrels.
"""

from pathlib import Path
import math
from collections import defaultdict


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_FILE = (
    PROJECT_ROOT
    / "results"
    / "bm25_contextual_biology_dev.run"
)

QRELS_FILE = (
    PROJECT_ROOT
    / "reteco_data"
    / "track2_recor"
    / "biology"
    / "qrels_dev.txt"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "bm25_contextual_biology_dev_metrics.txt"
)


# ============================================================
# 2. LOAD QRELS
# ============================================================

def load_qrels(path):
    """
    Load relevance judgments in TREC format.

    Format:
    query_id iteration document_id relevance
    """

    qrels = defaultdict(dict)

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) != 4:
                continue

            query_id, _, doc_id, relevance = parts

            qrels[query_id][doc_id] = int(relevance)

    return dict(qrels)


# ============================================================
# 3. LOAD RUN FILE
# ============================================================

def load_run(path):
    """
    Load retrieval results in TREC run format.

    Format:
    query_id Q0 document_id rank score system_name
    """

    run = defaultdict(list)

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) < 6:
                continue

            query_id = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])
            score = float(parts[4])

            run[query_id].append(
                (rank, doc_id, score)
            )

    # Sort results by rank
    for query_id in run:
        run[query_id].sort(key=lambda x: x[0])

    return dict(run)


# ============================================================
# 4. METRICS
# ============================================================

def dcg(relevances, k):
    """Calculate Discounted Cumulative Gain at rank k."""

    score = 0.0

    for i, rel in enumerate(relevances[:k]):
        score += (2 ** rel - 1) / math.log2(i + 2)

    return score


def ndcg_at_k(retrieved_ids, relevant_dict, k=10):
    """Calculate normalized DCG at k."""

    relevances = [
        relevant_dict.get(doc_id, 0)
        for doc_id in retrieved_ids[:k]
    ]

    actual_dcg = dcg(relevances, k)

    ideal_relevances = sorted(
        relevant_dict.values(),
        reverse=True
    )[:k]

    ideal_dcg = dcg(ideal_relevances, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def recall_at_k(retrieved_ids, relevant_ids, k):
    """Calculate Recall at rank k."""

    if not relevant_ids:
        return 0.0

    retrieved_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)

    return len(retrieved_set & relevant_set) / len(relevant_set)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """Calculate Reciprocal Rank."""

    relevant_set = set(relevant_ids)

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank

    return 0.0


def average_precision(retrieved_ids, relevant_ids):
    """Calculate Average Precision."""

    relevant_set = set(relevant_ids)

    if not relevant_set:
        return 0.0

    hits = 0
    sum_precision = 0.0

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            hits += 1
            sum_precision += hits / rank

    return sum_precision / len(relevant_set)


# ============================================================
# 5. EVALUATION
# ============================================================

def evaluate(qrels, run):
    """
    Evaluate retrieval results against qrels.

    Macro-average is computed over every query in qrels,
    including queries absent from the run file.
    """

    results = {}

    for query_id, relevant_dict in qrels.items():

        retrieved = run.get(query_id, [])

        retrieved_ids = [
            doc_id
            for _, doc_id, _ in retrieved
        ]

        relevant_ids = [
            doc_id
            for doc_id, rel in relevant_dict.items()
            if rel > 0
        ]

        results[query_id] = {
            "nDCG@10": ndcg_at_k(
                retrieved_ids,
                relevant_dict,
                10
            ),

            "Recall@10": recall_at_k(
                retrieved_ids,
                relevant_ids,
                10
            ),

            "Recall@100": recall_at_k(
                retrieved_ids,
                relevant_ids,
                100
            ),

            "MRR": reciprocal_rank(
                retrieved_ids,
                relevant_ids
            ),

            "MAP": average_precision(
                retrieved_ids,
                relevant_ids
            ),
        }

    return results


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("CONTEXTUAL BM25 BIOLOGY DEV EVALUATION")
    print("=" * 60)

    print(f"Run file  : {RUN_FILE}")
    print(f"Qrels file: {QRELS_FILE}")

    if not RUN_FILE.exists():
        raise FileNotFoundError(
            f"Run file not found: {RUN_FILE}"
        )

    if not QRELS_FILE.exists():
        raise FileNotFoundError(
            f"Qrels file not found: {QRELS_FILE}"
        )

    qrels = load_qrels(QRELS_FILE)
    run = load_run(RUN_FILE)

    print(f"\nQueries in qrels: {len(qrels)}")
    print(f"Queries in run  : {len(run)}")

    results = evaluate(qrels, run)

    # Macro-average metrics
    metric_names = [
        "nDCG@10",
        "Recall@10",
        "Recall@100",
        "MRR",
        "MAP",
    ]

    averages = {}

    for metric in metric_names:

        values = [
            result[metric]
            for result in results.values()
        ]

        averages[metric] = (
            sum(values) / len(values)
            if values else 0.0
        )

    # Print results
    print("\n" + "=" * 60)
    print("MACRO-AVERAGED RESULTS")
    print("=" * 60)

    for metric, value in averages.items():
        print(f"{metric:15s}: {value:.4f}")

    # Save metrics
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        file.write(
            "CONTEXTUAL BM25 BIOLOGY DEV EVALUATION\n"
        )

        file.write("=" * 60 + "\n\n")

        file.write("MACRO-AVERAGED RESULTS\n")

        for metric, value in averages.items():
            file.write(
                f"{metric:15s}: {value:.4f}\n"
            )

        file.write("\nPER-QUERY RESULTS\n")
        file.write("=" * 60 + "\n")

        for query_id, metric_values in results.items():

            file.write(f"\nQuery: {query_id}\n")

            for metric, value in metric_values.items():
                file.write(
                    f"{metric:15s}: {value:.4f}\n"
                )

    print(f"\nSaved metrics to: {OUTPUT_FILE}")
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
