
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BENCHMARK = (
    ROOT / "reteco_data" / "track2_recor"
    / "biology" / "benchmark_dev.json"
)

RUN_FILE = (
    ROOT / "results"
    / "weighted_rrf_contextual_biology_dev.run"
)

TOP_K_VALUES = [1, 3, 5, 10, 20, 50, 100]


def load_gold_documents():
    with open(BENCHMARK, "r", encoding="utf-8") as f:
        conversations = json.load(f)

    gold = {}

    for conversation in conversations:
        conversation_id = str(conversation["id"])

        for turn in conversation.get("turns", []):
            qid = "{}_turn_{}".format(
                conversation_id,
                turn["turn_id"]
            )

            gold[qid] = set(turn.get("gold_doc_ids", []))

    return gold


def load_rankings():
    rankings = {}

    with open(RUN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()

            if len(parts) != 6:
                continue

            qid = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])

            rankings.setdefault(qid, {})[doc_id] = rank

    return rankings


def main():
    gold = load_gold_documents()
    rankings = load_rankings()

    total_queries = len(gold)
    total_gold_docs = sum(len(docs) for docs in gold.values())

    print("=" * 65)
    print("TOP-K GOLD EVIDENCE COVERAGE ANALYSIS")
    print("=" * 65)

    print("Queries:", total_queries)
    print("Gold documents:", total_gold_docs)

    print("\n{:<10} {:<18} {:<20} {:<15}".format(
        "Top-K",
        "Queries Hit",
        "Query Coverage",
        "Gold Recall"
    ))

    print("-" * 65)

    results = []

    for k in TOP_K_VALUES:
        queries_hit = 0
        gold_found = 0

        for qid, gold_docs in gold.items():
            retrieved_ranks = rankings.get(qid, {})

            hit_docs = {
                doc_id
                for doc_id in gold_docs
                if retrieved_ranks.get(doc_id, 999999) <= k
            }

            gold_found += len(hit_docs)

            if hit_docs:
                queries_hit += 1

        query_coverage = queries_hit / total_queries
        gold_recall = gold_found / total_gold_docs

        results.append({
            "top_k": k,
            "queries_hit": queries_hit,
            "query_coverage": query_coverage,
            "gold_found": gold_found,
            "gold_recall": gold_recall
        })

        print("{:<10} {:<18} {:<20.2%} {:<15.2%}".format(
            k,
            "{}/{}".format(queries_hit, total_queries),
            query_coverage,
            gold_recall
        ))

    output = ROOT / "results" / "topk_coverage_analysis.json"

    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
