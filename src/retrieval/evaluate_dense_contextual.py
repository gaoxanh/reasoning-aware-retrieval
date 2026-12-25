from pathlib import Path
import math
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_FILE = PROJECT_ROOT / "results" / "dense_contextual_biology_dev.run"

QRELS_FILE = (
    PROJECT_ROOT
    / "reteco_data"
    / "track2_recor"
    / "biology"
    / "qrels_dev.txt"
)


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


def load_run(path):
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

            run[query_id].append((rank, doc_id, score))

    for query_id in run:
        run[query_id].sort(key=lambda x: x[0])

    return dict(run)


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


def evaluate(qrels, run):
    results = {}

    for query_id, relevant_dict in qrels.items():
        retrieved = run.get(query_id, [])

        retrieved_ids = [
            doc_id for _, doc_id, _ in retrieved
        ]

        relevant_ids = [
            doc_id
            for doc_id, rel in relevant_dict.items()
            if rel > 0
        ]

        results[query_id] = {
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

    return results


def main():
    print("=" * 60)
    print("DENSE CONTEXTUAL BIOLOGY DEV EVALUATION")
    print("=" * 60)

    qrels = load_qrels(QRELS_FILE)
    run = load_run(RUN_FILE)

    print("Queries in qrels:", len(qrels))
    print("Queries in run:", len(run))

    results = evaluate(qrels, run)

    metric_names = [
        "nDCG@10",
        "Recall@10",
        "Recall@100",
        "MRR",
        "MAP"
    ]

    averages = {}

    for metric in metric_names:
        values = [
            result[metric]
            for result in results.values()
        ]

        averages[metric] = sum(values) / len(values)

    print("\nMACRO-AVERAGED RESULTS")
    print("=" * 60)

    for metric, value in averages.items():
        print(f"{metric:15s}: {value:.4f}")

    output_file = (
        PROJECT_ROOT
        / "results"
        / "dense_contextual_biology_dev_metrics.txt"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        file.write("DENSE CONTEXTUAL BIOLOGY DEV EVALUATION\n")
        file.write("=" * 60 + "\n\n")

        for metric, value in averages.items():
            file.write(f"{metric:15s}: {value:.4f}\n")

        file.write("\nPER-QUERY RESULTS\n")
        file.write("=" * 60 + "\n")

        for query_id, metric_values in results.items():
            file.write(f"\nQuery: {query_id}\n")

            for metric, value in metric_values.items():
                file.write(f"{metric:15s}: {value:.4f}\n")

    print("\nSaved metrics to:", output_file)
    print("Evaluation completed.")


if __name__ == "__main__":
    main()