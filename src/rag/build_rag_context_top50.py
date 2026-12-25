
import json
from pathlib import Path
from collections import defaultdict

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RUN_FILE = ROOT / "results" / "weighted_rrf_contextual_biology_dev.run"

BENCHMARK_FILE = (
    ROOT / "reteco_data" / "track2_recor"
    / "biology" / "benchmark_dev.json"
)

OUTPUT_FILE = (
    ROOT / "results"
    / "rag_contextual_weighted_rrf_biology_top50_dev.jsonl"
)

PARQUET_PATH = (
    "hdfs://localhost:9000/IE212/dataset/processed/track2"
)

TOP_K = 50
MAX_CHARS_PER_PASSAGE = 3000


# ============================================================
# LOAD RETRIEVAL RUN
# ============================================================

def load_run():
    results = defaultdict(list)

    with open(RUN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 6:
                continue

            qid, _, doc_id, rank, score, _ = parts

            if int(rank) <= TOP_K:
                results[qid].append({
                    "doc_id": doc_id,
                    "rank": int(rank),
                    "score": float(score)
                })

    return results


# ============================================================
# LOAD BENCHMARK
# ============================================================

def load_benchmark():
    with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
        conversations = json.load(f)

    records = {}

    for conversation in conversations:
        conversation_id = str(conversation["id"])

        for turn in conversation.get("turns", []):
            qid = "{}_turn_{}".format(
                conversation_id,
                turn["turn_id"]
            )

            records[qid] = {
                "conversation_id": conversation_id,
                "turn_id": turn["turn_id"],
                "query": turn["query"],
                "history": turn.get("conversation_history", ""),
                "reference_answer": turn.get("answer", ""),
                "gold_doc_ids": turn.get("gold_doc_ids", [])
            }

    return records


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("BUILD RAG CONTEXT TOP-50")
    print("=" * 60)

    print("\nLoading retrieval run...")
    run_results = load_run()

    print("Loading benchmark...")
    benchmark = load_benchmark()

    print("Queries in run:", len(run_results))
    print("Benchmark turns:", len(benchmark))

    missing_qids = set(run_results) - set(benchmark)

    if missing_qids:
        raise ValueError(
            "Missing benchmark QIDs: {}".format(
                list(missing_qids)[:5]
            )
        )

    # Collect unique document IDs from Top-50.
    needed_doc_ids = {
        item["doc_id"]
        for documents in run_results.values()
        for item in documents
    }

    print("Unique documents required:", len(needed_doc_ids))

    # ========================================================
    # SPARK / HDFS
    # ========================================================

    print("\nStarting Spark...")

    spark = (
        SparkSession.builder
        .appName("IE212-RAG-Context-Top50")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )

    try:
        print("Reading Biology Parquet from HDFS...")

        corpus = (
            spark.read
            .parquet(PARQUET_PATH)
            .filter(col("domain") == "biology")
            .filter(col("doc_id").isin(list(needed_doc_ids)))
            .select("doc_id", "content")
        )

        documents = {}

        for row in corpus.toLocalIterator():
            documents[row["doc_id"]] = row["content"]

        print("Document contents loaded:", len(documents))

        missing_docs = needed_doc_ids - set(documents)

        print("Missing documents:", len(missing_docs))

        if missing_docs:
            print("Examples:", list(missing_docs)[:5])

        # ====================================================
        # BUILD OUTPUT
        # ====================================================

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        written = 0
        passage_counts = defaultdict(int)

        with open(OUTPUT_FILE, "w", encoding="utf-8") as out:

            for qid, retrieved in run_results.items():

                record = benchmark[qid]
                passages = []

                # Keep original RRF ranking order.
                for item in retrieved:

                    doc_id = item["doc_id"]
                    content = documents.get(doc_id)

                    if content is None:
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
                    json.dumps(
                        output_record,
                        ensure_ascii=False
                    ) + "\n"
                )

                written += 1
                passage_counts[len(passages)] += 1

        # ====================================================
        # SUMMARY
        # ====================================================

        print("\n" + "=" * 60)
        print("TOP-50 CONTEXT BUILD SUMMARY")
        print("=" * 60)

        print("Queries written:", written)
        print("Unique documents loaded:", len(documents))
        print("Missing documents:", len(missing_docs))
        print("Passages per query:", dict(sorted(passage_counts.items())))
        print("Output:", OUTPUT_FILE)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
