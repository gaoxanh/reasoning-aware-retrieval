import re
import time
from collections import defaultdict

from pyspark.sql import SparkSession
from rank_bm25 import BM25Okapi

DOMAIN = "biology"
PROCESSED_PATH = "hdfs://localhost:9000/IE212/dataset/processed/track2"


def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def load_domain_corpus(domain):
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName(f"IE212_BM25_{domain}")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet(PROCESSED_PATH).filter(f"domain = '{domain}'")

    docs = df.select("doc_id", "content").collect()

    spark.stop()

    return docs


def main():
    start = time.time()

    print(f"Loading domain: {DOMAIN}")
    docs = load_domain_corpus(DOMAIN)

    print("Documents loaded:", len(docs))

    print("Tokenizing corpus...")
    tokenized_corpus = [tokenize(row["content"]) for row in docs]

    print("Building BM25 index...")
    bm25 = BM25Okapi(tokenized_corpus)

    elapsed = time.time() - start

    print("\n========== BM25 RESULT ==========")
    print("Domain:", DOMAIN)
    print("Documents:", len(docs))
    print(f"Index build time: {elapsed:.2f} seconds")

    query = "How do insects respond to artificial light?"

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:10]

    print("\n========== SAMPLE QUERY ==========")
    print(query)

    for rank, idx in enumerate(top_indices, start=1):
        print(f"\nRank {rank}")
        print("Doc ID:", docs[idx]["doc_id"])
        print("Score:", scores[idx])
        print("Content preview:", docs[idx]["content"][:300])


if __name__ == "__main__":
    main()