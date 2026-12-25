from pathlib import Path
from collections import defaultdict
import math
import time
import json


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BM25_RUN = PROJECT_ROOT / "results" / "bm25_biology_dev.run"
DENSE_RUN = PROJECT_ROOT / "results" / "dense_biology_dev.run"

QRELS_FILE = (
    PROJECT_ROOT
    / "reteco_data"
    / "track2_recor"
    / "biology"
    / "qrels_dev.txt"
)

RESULTS_DIR = PROJECT_ROOT / "results"

TOP_K = 100
RRF_K = 60

BM25_WEIGHTS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_run(path):

    run = defaultdict(dict)

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) < 6:
                continue

            query_id = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])

            run[query_id][doc_id] = rank

    return dict(run)


def load_qrels(path):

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
# 3. WEIGHTED RRF
# ============================================================

def weighted_rrf(bm25_run, dense_run, alpha):

    results = []

    query_ids = sorted(
        set(bm25_run) | set(dense_run)
    )

    for query_id in query_ids:

        bm25_docs = bm25_run.get(query_id, {})
        dense_docs = dense_run.get(query_id, {})

        all_docs = set(bm25_docs) | set(dense_docs)

        fused_scores = {}

        for doc_id in all_docs:

            bm25_score = 0.0
            dense_score = 0.0

            if doc_id in bm25_docs:
                bm25_score = 1.0 / (
                    RRF_K + bm25_docs[doc_id]
                )

            if doc_id in dense_docs:
                dense_score = 1.0 / (
                    RRF_K + dense_docs[doc_id]
                )

            fused_scores[doc_id] = (
                alpha * bm25_score
                + (1 - alpha) * dense_score
            )

        ranked_docs = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0])
        )[:TOP_K]

        for rank, (doc_id, score) in enumerate(
            ranked_docs, start=1
        ):

            results.append({
                "query_id": query_id,
                "doc_id": doc_id,
                "rank": rank,
                "score": score
            })

    return results


# ============================================================
# 4. METRICS
# ============================================================

def dcg(relevances, k):

    return sum(
        (2 ** rel - 1) / math.log2(i + 2)
        for i, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(retrieved_ids, relevant_dict, k=10):

    relevances = [
        relevant_dict.get(doc_id, 0)
        for doc_id in retrieved_ids[:k]
    ]

    actual = dcg(relevances, k)

    ideal = sorted(
        relevant_dict.values(),
        reverse=True
    )[:k]

    ideal_score = dcg(ideal, k)

    return actual / ideal_score if ideal_score else 0.0


def recall_at_k(retrieved_ids, relevant_ids, k):

    if not relevant_ids:
        return 0.0

    return len(
        set(retrieved_ids[:k]) & set(relevant_ids)
    ) / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):

    relevant_set = set(relevant_ids)

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant_set:
            return 1.0 / rank

    return 0.0


def average_precision(retrieved_ids, relevant_ids):

    relevant_set = set(relevant_ids)

    if not relevant_set:
        return 0.0

    hits = 0
    total = 0.0

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant_set:
            hits += 1
            total += hits / rank

    return total / len(relevant_set)


def evaluate(qrels, run_results):

    run = defaultdict(list)

    for item in run_results:

        run[item["query_id"]].append(
            (item["rank"], item["doc_id"])
        )

    metrics = defaultdict(list)

    for query_id, relevant_dict in qrels.items():

        retrieved = sorted(
            run.get(query_id, []),
            key=lambda x: x[0]
        )

        retrieved_ids = [
            doc_id for _, doc_id in retrieved
        ]

        relevant_ids = [
            doc_id
            for doc_id, rel in relevant_dict.items()
            if rel > 0
        ]

        metrics["nDCG@10"].append(
            ndcg_at_k(retrieved_ids, relevant_dict, 10)
        )

        metrics["Recall@10"].append(
            recall_at_k(retrieved_ids, relevant_ids, 10)
        )

        metrics["Recall@100"].append(
            recall_at_k(retrieved_ids, relevant_ids, 100)
        )

        metrics["MRR"].append(
            reciprocal_rank(retrieved_ids, relevant_ids)
        )

        metrics["MAP"].append(
            average_precision(retrieved_ids, relevant_ids)
        )

    return {
        name: sum(values) / len(values)
        for name, values in metrics.items()
    }


# ============================================================
# 5. EXPORT RUN
# ============================================================

def export_run(results, output_path):

    with open(output_path, "w", encoding="utf-8") as file:

        for item in results:

            file.write(
                f"{item['query_id']} "
                f"Q0 "
                f"{item['doc_id']} "
                f"{item['rank']} "
                f"{item['score']:.8f} "
                f"Weighted_RRF\n"
            )


# ============================================================
# 6. MAIN EXPERIMENT
# ============================================================

def main():

    start_time = time.time()

    print("=" * 65)
    print("WEIGHTED RRF PARAMETER EXPERIMENT")
    print("=" * 65)

    print("\n[1] Loading retrieval runs...")

    bm25_run = load_run(BM25_RUN)
    dense_run = load_run(DENSE_RUN)
    qrels = load_qrels(QRELS_FILE)

    if set(bm25_run) != set(dense_run):
        raise ValueError("BM25 and Dense query IDs do not match.")

    if set(qrels) != set(bm25_run):
        raise ValueError("Qrels and retrieval query IDs do not match.")

    print("BM25 queries:", len(bm25_run))
    print("Dense queries:", len(dense_run))
    print("Qrels queries:", len(qrels))

    print("\n[2] Testing weighted RRF configurations...")

    experiment_results = []
    saved_runs = {}

    for alpha in BM25_WEIGHTS:

        dense_weight = 1 - alpha

        print(
            f"\nTesting BM25={alpha:.1f}, "
            f"Dense={dense_weight:.1f}"
        )

        run_results = weighted_rrf(
            bm25_run,
            dense_run,
            alpha
        )

        metrics = evaluate(qrels, run_results)

        experiment_results.append({
            "bm25_weight": alpha,
            "dense_weight": dense_weight,
            **metrics
        })

        saved_runs[alpha] = run_results

        print(
            f"nDCG@10={metrics['nDCG@10']:.4f} | "
            f"Recall@100={metrics['Recall@100']:.4f}"
        )

    # Select best configuration by nDCG@10
    best = max(
        experiment_results,
        key=lambda x: x["nDCG@10"]
    )

    best_alpha = best["bm25_weight"]

    print("\n[3] Experiment summary")

    print("-" * 85)

    print(
        f"{'BM25':<10}"
        f"{'Dense':<10}"
        f"{'nDCG@10':<12}"
        f"{'Recall@10':<12}"
        f"{'Recall@100':<13}"
        f"{'MRR':<10}"
        f"{'MAP':<10}"
    )

    for item in experiment_results:

        print(
            f"{item['bm25_weight']:<10.1f}"
            f"{item['dense_weight']:<10.1f}"
            f"{item['nDCG@10']:<12.4f}"
            f"{item['Recall@10']:<12.4f}"
            f"{item['Recall@100']:<13.4f}"
            f"{item['MRR']:<10.4f}"
            f"{item['MAP']:<10.4f}"
        )

    print("-" * 85)

    print("\n[4] Saving best configuration...")

    best_run_path = RESULTS_DIR / "weighted_rrf_biology_dev.run"

    export_run(
        saved_runs[best_alpha],
        best_run_path
    )

    metrics_path = (
        RESULTS_DIR / "weighted_rrf_biology_dev_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:

        json.dump(
            {
                "best_configuration": best,
                "all_experiments": experiment_results,
                "rrf_k": RRF_K,
                "top_k": TOP_K
            },
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("WEIGHTED RRF EXPERIMENT COMPLETED")
    print("=" * 65)

    print("Best BM25 weight:", best_alpha)
    print("Best Dense weight:", 1 - best_alpha)
    print(f"Best nDCG@10: {best['nDCG@10']:.4f}")
    print("Best run:", best_run_path)
    print("Metrics:", metrics_path)

    print(
        f"\nTotal execution time: "
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()