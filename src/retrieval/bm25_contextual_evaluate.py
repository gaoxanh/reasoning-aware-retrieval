
import json
import re
import time
from pathlib import Path

from pyspark.sql import SparkSession
from rank_bm25 import BM25Okapi

DOMAIN = "biology"
PROCESSED_PATH = "hdfs://localhost:9000/IE212/dataset/processed/track2"

QUERY_FILE = Path("results/contextual_biology_dev.json")
OUTPUT_FILE = Path("results/bm25_contextual_biology_dev.run")

TOP_K = 100


def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def load_domain_corpus(domain):
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName(f"IE212_BM25_Contextual_{domain}")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet(PROCESSED_PATH).filter(
        f"domain = '{domain}'"
    )

    docs = df.select("doc_id", "content").collect()

    spark.stop()
    return docs


def load_contextual_queries():
    with open(QUERY_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data


def main():
    start = time.time()

    print("Loading Biology corpus from HDFS...")
    docs = load_domain_corpus(DOMAIN)
    print("Documents loaded:", len(docs))

    print("Tokenizing corpus...")
    tokenized_corpus = [
        tokenize(row["content"]) for row in docs
    ]

    print("Building BM25 index...")
    bm25 = BM25Okapi(tokenized_corpus)

    print("Loading contextual queries...")
    queries = load_contextual_queries()
    print("Queries loaded:", len(queries))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    total_results = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for query_data in queries:
            qid = str(query_data["query_id"])
            query_text = query_data["contextual_query"]

            query_tokens = tokenize(query_text)
            scores = bm25.get_scores(query_tokens)

            top_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:TOP_K]

            for rank, idx in enumerate(top_indices, start=1):
                doc_id = docs[idx]["doc_id"]
                score = float(scores[idx])

                out.write(
                    f"{qid} Q0 {doc_id} {rank} {score:.8f} BM25_CONTEXTUAL\n"
                )
                total_results += 1

    elapsed = time.time() - start

    print("\n========== CONTEXTUAL BM25 RESULT ==========")
    print("Domain:", DOMAIN)
    print("Documents:", len(docs))
    print("Queries:", len(queries))
    print("Top-K:", TOP_K)
    print("Results:", total_results)
    print(f"Total time: {elapsed:.2f} seconds")
    print("Saved to:", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    main()
