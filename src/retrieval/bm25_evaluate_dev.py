
"""
IE212 - RETECO Track 2
BM25 Retrieval Evaluation - Biology Dev

Purpose:
    1. Load the processed Biology corpus from HDFS (Parquet).
    2. Load Biology benchmark development conversations.
    3. Extract individual queries from each conversation turn.
    4. Retrieve Top-100 documents using BM25.
    5. Export results in TREC run-file format.

This script is a baseline retrieval experiment.
No hyperparameter tuning is performed.
"""

import json
import re
import time
from pathlib import Path

from pyspark.sql import SparkSession
from rank_bm25 import BM25Okapi


# ============================================================
# 1. CONFIGURATION
# ============================================================

# HDFS location of the processed corpus
PROCESSED_PATH = "hdfs://localhost:9000/IE212/dataset/processed/track2"

# Only evaluate the Biology domain in this experiment
DOMAIN = "biology"

# Local benchmark file
BENCHMARK_PATH = Path(
    "reteco_data/track2_recor/biology/benchmark_dev.json"
)

# Output TREC run file
OUTPUT_PATH = Path("results/bm25_biology_dev.run")

# Retrieve the top 100 documents for each query
TOP_K = 100


# ============================================================
# 2. TEXT TOKENIZATION
# ============================================================

def tokenize(text):
    """
    Convert text into lowercase alphanumeric tokens.

    This is a simple baseline tokenizer:
        - lowercase conversion
        - extract alphanumeric tokens

    No stemming or stopword removal is applied.
    """

    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


# ============================================================
# 3. LOAD CORPUS FROM HDFS
# ============================================================

def load_domain_corpus(domain):
    """
    Load the processed Parquet corpus from HDFS.

    Spark is used to read the distributed dataset.
    The corpus is filtered to the specified domain before
    collecting documents for BM25 indexing.
    """

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName(f"IE212_BM25_Evaluation_{domain}")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    df = (
        spark.read.parquet(PROCESSED_PATH)
        .filter(f"domain = '{domain}'")
    )

    docs = df.select("doc_id", "content").collect()

    documents = [
        {
            "doc_id": row["doc_id"],
            "content": row["content"]
        }
        for row in docs
    ]

    spark.stop()

    return documents


# ============================================================
# 4. LOAD DEVELOPMENT QUERIES
# ============================================================

def load_dev_queries():
    """
    Extract queries from all conversations in benchmark_dev.json.

    Query ID format:
        conversation_id_turn_turn_id

    Example:
        2_turn_1
        2_turn_2
        2_turn_3

    Each conversational turn is treated as an individual
    retrieval query in this baseline experiment.
    """

    with open(BENCHMARK_PATH, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    queries = []

    for conversation in benchmark:

        conversation_id = conversation["id"]

        for turn in conversation["turns"]:

            query_id = (
                f"{conversation_id}_turn_{turn['turn_id']}"
            )

            query_text = turn["query"]

            queries.append({
                "query_id": query_id,
                "query": query_text
            })

    return queries


# ============================================================
# 5. BUILD BM25 INDEX
# ============================================================

def build_bm25_index(documents):
    """
    Tokenize the corpus and construct a BM25 index.

    BM25Okapi is used as the lexical retrieval algorithm.
    """

    print("Tokenizing corpus...")

    tokenized_corpus = [
        tokenize(doc["content"])
        for doc in documents
    ]

    print("Building BM25 index...")

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, tokenized_corpus


# ============================================================
# 6. RETRIEVE DOCUMENTS
# ============================================================

def retrieve(bm25, documents, queries, top_k):
    """
    Retrieve the top-k documents for every query.

    Results are sorted by BM25 score in descending order.
    """

    run_results = []

    for query_data in queries:

        query_id = query_data["query_id"]
        query_text = query_data["query"]

        query_tokens = tokenize(query_text)

        # Skip queries that produce no tokens
        if not query_tokens:
            continue

        scores = bm25.get_scores(query_tokens)

        top_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )[:top_k]

        for rank, index in enumerate(top_indices, start=1):

            run_results.append({
                "query_id": query_id,
                "doc_id": documents[index]["doc_id"],
                "rank": rank,
                "score": float(scores[index])
            })

    return run_results


# ============================================================
# 7. EXPORT TREC RUN FILE
# ============================================================

def export_trec_run(run_results, output_path):
    """
    Export retrieval results using the standard TREC run format.

    Format:
        query_id Q0 doc_id rank score system_name

    This format can subsequently be used with TREC-compatible
    evaluation tools.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:

        for result in run_results:

            line = (
                f"{result['query_id']} "
                f"Q0 "
                f"{result['doc_id']} "
                f"{result['rank']} "
                f"{result['score']:.8f} "
                f"BM25_Biology\n"
            )

            file.write(line)


# ============================================================
# 8. MAIN EXPERIMENT
# ============================================================

def main():

    experiment_start = time.time()

    print("=" * 60)
    print("IE212 - BM25 BIOLOGY DEV EVALUATION")
    print("=" * 60)

    # Load corpus
    print("\n[1] Loading Biology corpus from HDFS...")

    documents = load_domain_corpus(DOMAIN)

    print("Documents loaded:", len(documents))

    # Load queries
    print("\n[2] Loading development queries...")

    queries = load_dev_queries()

    print("Queries loaded:", len(queries))

    # Build index
    print("\n[3] Building BM25 index...")

    index_start = time.time()

    bm25, tokenized_corpus = build_bm25_index(documents)

    index_time = time.time() - index_start

    print(f"Index construction time: {index_time:.2f} seconds")

    # Retrieve
    print("\n[4] Running retrieval...")

    retrieval_start = time.time()

    run_results = retrieve(
        bm25,
        documents,
        queries,
        TOP_K
    )

    retrieval_time = time.time() - retrieval_start

    print("Retrieval results:", len(run_results))
    print(f"Retrieval time: {retrieval_time:.2f} seconds")

    # Export
    print("\n[5] Exporting TREC run file...")

    export_trec_run(
        run_results,
        OUTPUT_PATH
    )

    total_time = time.time() - experiment_start

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETED")
    print("=" * 60)

    print("Domain:", DOMAIN)
    print("Documents:", len(documents))
    print("Queries:", len(queries))
    print("Top-K:", TOP_K)
    print(f"Index time: {index_time:.2f} seconds")
    print(f"Retrieval time: {retrieval_time:.2f} seconds")
    print(f"Total time: {total_time:.2f} seconds")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
