
import json
from pathlib import Path
from collections import defaultdict

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_FILE = PROJECT_ROOT / "results" / "weighted_rrf_contextual_biology_dev.run"
BENCHMARK_FILE = (
    PROJECT_ROOT / "reteco_data" / "track2_recor"
    / "biology" / "benchmark_dev.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "results"
    / "rag_contextual_weighted_rrf_biology_dev.jsonl"
)

PARQUET_PATH = "hdfs://localhost:9000/IE212/dataset/processed/track2"

TOP_K = 5
MAX_CHARS_PER_PASSAGE = 3000


def load_run(path):
    """Read TREC run and keep top-K documents for every query."""
    results = defaultdict(list)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 6:
                continue

            qid, _, doc_id, rank, score, _ = parts

            if len(results[qid]) < TOP_K:
                results[qid].append({
                    "doc_id": doc_id,
                    "rank": int(rank),
                    "score": float(score)
                })

    return results


def load_benchmark(path):
    """Map each query ID to its own turn-level reference answer."""
    records = {}

    with open(path, "r", encoding="utf-8") as f:
        conversations = json.load(f)

    for conversation in conversations:
        conversation_id = str(conversation["id"])

        for turn in conversation.get("turns", []):
            turn_id = int(turn["turn_id"])
            qid = f"{conversation_id}_turn_{turn_id}"

            records[qid] = {
                "conversation_id": conversation_id,
                "turn_id": turn_id,
                "query": turn["query"],
                "history": turn.get("conversation_history", ""),
                "reference_answer": turn.get("answer", ""),
                "gold_doc_ids": turn.get("gold_doc_ids", [])
            }

    return records


def main():
    print("Loading retrieval results...")
    run_results = load_run(RUN_FILE)

    print("Loading benchmark...")
    benchmark = load_benchmark(BENCHMARK_FILE)

    print("Run queries:", len(run_results))
    print("Benchmark turns:", len(benchmark))

    missing = set(run_results) - set(benchmark)
    if missing:
        raise ValueError(
            f"Run contains {len(missing)} qids missing from benchmark. "
            f"Examples: {list(missing)[:5]}"
        )

    # Collect only document IDs needed by top-K retrieval results.
    needed_doc_ids = {
        item["doc_id"]
        for documents in run_results.values()
        for item in documents
    }

    print("Unique retrieved documents:", len(needed_doc_ids))

    print("Starting Spark...")
    spark = (
        SparkSession.builder
        .appName("IE212-RAG-Context-Builder")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )

    try:
        print("Reading processed Biology corpus from HDFS...")

        corpus = (
            spark.read
            .parquet(PARQUET_PATH)
            .filter(col("domain") == "biology")
            .filter(col("doc_id").isin(list(needed_doc_ids)))
            .select("doc_id", "content")
        )

        documents = {
            row["doc_id"]: row["content"]
            for row in corpus.toLocalIterator()
        }

        print("Retrieved document contents:", len(documents))

        missing_docs = needed_doc_ids - set(documents)
        if missing_docs:
            print("WARNING: Missing documents:", len(missing_docs))
            print("Examples:", list(missing_docs)[:5])

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        written = 0

        with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
            for qid, retrieved in run_results.items():
                record = benchmark[qid]
                passages = []

                # Preserve RRF ranking order.
                for item in retrieved:
                    doc_id = item["doc_id"]
                    content = documents.get(doc_id)

                    if not content:
                        continue

                    passages.append({
                        "doc_id": doc_id,
                        "rank": item["rank"],
                        "score": item["score"],
                        "content": content[:MAX_CHARS_PER_PASSAGE]
                    })

                output_record = {
                    "query_id": qid,
                    "conversation_id": record["conversation_id"],
                    "turn_id": record["turn_id"],
                    "query": record["query"],
                    "conversation_history": record["history"],
                    "reference_answer": record["reference_answer"],
                    "gold_doc_ids": record["gold_doc_ids"],
                    "retrieved_passages": passages
                }

                out.write(
                    json.dumps(output_record, ensure_ascii=False) + "\n"
                )
                written += 1

        print("\n=== RAG CONTEXT BUILD SUMMARY ===")
        print("Queries written:", written)
        print("Top-K:", TOP_K)
        print("Passages per query: up to", TOP_K)
        print("Output:", OUTPUT_FILE)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
