
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BENCHMARK = ROOT / "reteco_data" / "track2_recor" / "biology" / "benchmark_dev.json"
RUN_FILE = ROOT / "results" / "weighted_rrf_contextual_biology_dev.run"


def main():
    # Load gold documents for every query turn.
    with open(BENCHMARK, "r", encoding="utf-8") as f:
        conversations = json.load(f)

    gold_by_qid = {}

    for conversation in conversations:
        conversation_id = str(conversation["id"])

        for turn in conversation.get("turns", []):
            qid = "{}_turn_{}".format(
                conversation_id,
                turn["turn_id"]
            )
            gold_by_qid[qid] = set(turn.get("gold_doc_ids", []))

    # Load document ranks from the TREC run.
    ranks_by_qid = {}

    with open(RUN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()

            if len(parts) != 6:
                continue

            qid = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])

            ranks_by_qid.setdefault(qid, {})[doc_id] = rank

    # Audit gold document ranks.
    buckets = Counter()
    queries_with_gold = set()
    missed_queries = []
    total_gold = 0
    found_gold = 0

    for qid, gold_docs in gold_by_qid.items():
        query_has_gold = False

        for doc_id in gold_docs:
            total_gold += 1
            rank = ranks_by_qid.get(qid, {}).get(doc_id)

            if rank is None:
                buckets["Not in top 100"] += 1
                continue

            found_gold += 1
            query_has_gold = True

            if rank <= 5:
                buckets["1-5"] += 1
            elif rank <= 10:
                buckets["6-10"] += 1
            elif rank <= 20:
                buckets["11-20"] += 1
            elif rank <= 50:
                buckets["21-50"] += 1
            else:
                buckets["51-100"] += 1

        if query_has_gold:
            queries_with_gold.add(qid)
        else:
            missed_queries.append(qid)

    print("=== GOLD RANK DISTRIBUTION ===")

    order = [
        "1-5",
        "6-10",
        "11-20",
        "21-50",
        "51-100",
        "Not in top 100"
    ]

    for label in order:
        print("{}: {}".format(label, buckets[label]))

    print("\nGold docs found in top 100: {}/{}".format(
        found_gold, total_gold
    ))

    print("Queries with >=1 gold in top 100: {}/{}".format(
        len(queries_with_gold), len(gold_by_qid)
    ))

    print("Queries with no gold in top 100:", len(missed_queries))
    print("Missed QIDs:", missed_queries)


if __name__ == "__main__":
    main()
