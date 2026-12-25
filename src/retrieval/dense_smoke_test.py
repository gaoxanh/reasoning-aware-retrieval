"""
Small smoke test for the IE212 Dense Retrieval pipeline.

Tests:
1. Spark can read Biology data from HDFS.
2. Sentence Transformers model loads.
3. 16 documents can be embedded on CPU.
4. Embeddings have the expected shape and finite values.
"""

import os
import numpy as np

from pyspark.sql import SparkSession
from sentence_transformers import SentenceTransformer


def main():
    """Run a small end-to-end embedding test."""

   

    print("[1] Starting Spark...", flush=True)

    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("IE212-Dense-Smoke-Test")
        .getOrCreate()
    )

    try:
        print("[2] Reading Biology documents...", flush=True)

        df = (
            spark.read.parquet(
                "hdfs://localhost:9000/IE212/dataset/processed/track2"
            )
            .filter("domain = 'biology'")
            .select("doc_id", "content")
            .limit(16)
        )

        rows = df.collect()

        print(f"Docs: {len(rows)}", flush=True)

        if len(rows) == 0:
            raise RuntimeError("No documents retrieved.")

        print("[3] Loading model...", flush=True)

        model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

        print("[4] Encoding...", flush=True)

        texts = [row["content"] for row in rows]

        vectors = model.encode(
            texts,
            batch_size=4,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        print("Shape:", vectors.shape, flush=True)
        print("Finite:", np.isfinite(vectors).all(), flush=True)

        assert vectors.shape == (len(rows), 384)
        assert np.isfinite(vectors).all()

        print("\nSMOKE TEST PASS", flush=True)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()