"""
Dense embedding pipeline for IE212 RETECO Track 2 - Biology.

Streams processed Biology documents from HDFS using Spark's iterator,
encodes small batches with Sentence Transformers, and saves resumable
embedding checkpoints locally.

Designed to reduce driver memory usage on machines with limited RAM.
"""

import os
import json
import time
import gc

import numpy as np
from pyspark.sql import SparkSession
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

HDFS_PATH = "hdfs://localhost:9000/IE212/dataset/processed/track2"

OUTPUT_DIR = "results/dense_biology"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 16
ENCODE_BATCH_SIZE = 16

TARGET_DOMAIN = "biology"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# SPARK
# ============================================================

def create_spark():
    """Create a Spark session configured for local streaming retrieval."""
    return (
        SparkSession.builder
        .appName("IE212-Dense-Embedding-Biology")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


# ============================================================
# CHECKPOINT UTILITIES
# ============================================================

def get_checkpoint_path():
    """Return the path to the embedding progress checkpoint."""
    return os.path.join(
        CHECKPOINT_DIR,
        "embedding_checkpoint.json"
    )


def load_checkpoint():
    """Load completed batch information if a checkpoint exists."""
    path = get_checkpoint_path()

    if not os.path.exists(path):
        return 0, 0

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return (
        data.get("completed_batches", 0),
        data.get("completed_documents", 0)
    )


def save_checkpoint(batch_number, completed_documents, total_documents):
    """Persist embedding progress after each completed batch."""
    data = {
        "completed_batches": batch_number,
        "completed_documents": completed_documents,
        "total_documents": total_documents
    }

    with open(get_checkpoint_path(), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("IE212 DENSE RETRIEVAL - BIOLOGY")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. READ HDFS CORPUS
    # --------------------------------------------------------

    print("\n[1] Connecting to Spark and reading HDFS...")

    spark = create_spark()

    df = (
        spark.read.parquet(HDFS_PATH)
        .filter(f"domain = '{TARGET_DOMAIN}'")
        .select("doc_id", "content")
        .orderBy("doc_id")
    )

    total_documents = df.count()

    print(f"Biology documents: {total_documents:,}")

    # --------------------------------------------------------
    # 2. LOAD CHECKPOINT
    # --------------------------------------------------------

    completed_batches, completed_documents = load_checkpoint()

    print("\n[2] Checkpoint status:")
    print(f"Completed batches: {completed_batches}")
    print(f"Completed documents: {completed_documents:,}")

    # --------------------------------------------------------
    # 3. LOAD MODEL
    # --------------------------------------------------------

    print("\n[3] Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Model loaded.")

    # --------------------------------------------------------
    # 4. STREAM DOCUMENTS
    # --------------------------------------------------------

    print("\n[4] Streaming documents from Spark...")

    batch_number = completed_batches
    processed_documents = 0

    batch_ids = []
    batch_texts = []

    iterator = df.toLocalIterator()

    for row in iterator:

        doc_id = row["doc_id"]
        content = row["content"]

        # Skip documents already encoded in previous checkpoints
        if processed_documents < completed_documents:
            processed_documents += 1
            continue

        batch_ids.append(doc_id)
        batch_texts.append(content)

        processed_documents += 1

        if len(batch_texts) >= BATCH_SIZE:

            # Skip batches already checkpointed
            if batch_number >= completed_batches:

                print(
                    f"\nEncoding batch {batch_number + 1} "
                    f"({processed_documents:,}/{total_documents:,})"
                )

                embeddings = model.encode(
                    batch_texts,
                    batch_size=ENCODE_BATCH_SIZE,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )

                embeddings = np.asarray(
                    embeddings,
                    dtype=np.float32
                )

                # Save embedding batch
                emb_path = os.path.join(
                    CHECKPOINT_DIR,
                    f"embeddings_{batch_number}.npy"
                )

                meta_path = os.path.join(
                    CHECKPOINT_DIR,
                    f"metadata_{batch_number}.json"
                )

                np.save(emb_path, embeddings)

                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        [{"doc_id": x} for x in batch_ids],
                        f,
                        ensure_ascii=False
                    )

                save_checkpoint(
                    batch_number + 1,
                    processed_documents,
                    total_documents
                )

                print("Checkpoint saved.")

                del embeddings
                gc.collect()

            batch_number += 1

            batch_ids = []
            batch_texts = []

    # --------------------------------------------------------
    # 5. PROCESS LAST PARTIAL BATCH
    # --------------------------------------------------------

    if batch_texts:

        if batch_number >= completed_batches:

            print(
                f"\nEncoding final batch "
                f"({processed_documents:,}/{total_documents:,})"
            )

            embeddings = model.encode(
                batch_texts,
                batch_size=ENCODE_BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            embeddings = np.asarray(
                embeddings,
                dtype=np.float32
            )

            emb_path = os.path.join(
                CHECKPOINT_DIR,
                f"embeddings_{batch_number}.npy"
            )

            meta_path = os.path.join(
                CHECKPOINT_DIR,
                f"metadata_{batch_number}.json"
            )

            np.save(emb_path, embeddings)

            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    [{"doc_id": x} for x in batch_ids],
                    f,
                    ensure_ascii=False
                )

            save_checkpoint(
                batch_number + 1,
                processed_documents,
                total_documents
            )

            del embeddings
            gc.collect()

        batch_number += 1

    # --------------------------------------------------------
    # 6. STOP SPARK
    # --------------------------------------------------------

    print("\n[5] Stopping Spark...")

    spark.stop()

    # --------------------------------------------------------
    # 7. CONSOLIDATE CHECKPOINTS
    # --------------------------------------------------------

    print("\n[6] Consolidating embedding files...")

    embedding_parts = []
    metadata_parts = []

    total_batches = batch_number

    for i in range(total_batches):

        emb_path = os.path.join(
            CHECKPOINT_DIR,
            f"embeddings_{i}.npy"
        )

        meta_path = os.path.join(
            CHECKPOINT_DIR,
            f"metadata_{i}.json"
        )

        if not os.path.exists(emb_path):
            raise FileNotFoundError(emb_path)

        if not os.path.exists(meta_path):
            raise FileNotFoundError(meta_path)

        embedding_parts.append(
            np.load(emb_path)
        )

        with open(meta_path, "r", encoding="utf-8") as f:
            metadata_parts.extend(json.load(f))

    all_embeddings = np.concatenate(
        embedding_parts,
        axis=0
    )

    # --------------------------------------------------------
    # 8. SAVE FINAL FILES
    # --------------------------------------------------------

    final_embedding_path = os.path.join(
        OUTPUT_DIR,
        "biology_embeddings.npy"
    )

    final_metadata_path = os.path.join(
        OUTPUT_DIR,
        "biology_metadata.json"
    )

    np.save(final_embedding_path, all_embeddings)

    with open(final_metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            metadata_parts,
            f,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # 9. SUMMARY
    # --------------------------------------------------------

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("DENSE EMBEDDING COMPLETED")
    print("=" * 60)

    print(f"Documents: {len(metadata_parts):,}")
    print(f"Embedding shape: {all_embeddings.shape}")
    print(f"Elapsed time: {elapsed_time / 60:.2f} minutes")
    print(f"Embeddings: {final_embedding_path}")
    print(f"Metadata: {final_metadata_path}")

    del all_embeddings
    del embedding_parts
    gc.collect()


if __name__ == "__main__":
    main()