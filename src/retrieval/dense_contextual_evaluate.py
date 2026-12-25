import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDINGS_PATH = Path(
    "results/dense_biology/biology_embeddings.npy"
)

METADATA_PATH = Path(
    "results/dense_biology/biology_metadata.json"
)

QUERIES_PATH = Path(
    "results/contextual_biology_dev.json"
)

OUTPUT_PATH = Path(
    "results/dense_contextual_biology_dev.run"
)

TOP_K = 100
BATCH_SIZE = 8

SYSTEM_NAME = "Dense_Contextual"


# ============================================================
# 2. LOAD DOCUMENT METADATA
# ============================================================

def load_metadata():

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    doc_ids = [
        str(item["doc_id"])
        for item in metadata
    ]

    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Duplicate document IDs detected.")

    return doc_ids


# ============================================================
# 3. LOAD CONTEXTUAL QUERIES
# ============================================================

def load_contextual_queries():

    with open(QUERIES_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    queries = []

    for item in data:

        query_id = item["query_id"]
        query_text = item["contextual_query"].strip()

        if not query_text:
            raise ValueError(
                f"Empty contextual query: {query_id}"
            )

        queries.append({
            "query_id": query_id,
            "query": query_text
        })

    query_ids = [
        item["query_id"] for item in queries
    ]

    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs detected.")

    return queries


# ============================================================
# 4. DENSE RETRIEVAL
# ============================================================

def retrieve_dense(
    model,
    embeddings,
    doc_ids,
    queries
):

    results = []

    query_texts = [
        item["query"] for item in queries
    ]

    query_ids = [
        item["query_id"] for item in queries
    ]

    print("\nEncoding contextual queries...")

    query_embeddings = model.encode(
        query_texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    query_embeddings = query_embeddings.astype(
        np.float32,
        copy=False
    )

    print("Query embeddings:", query_embeddings.shape)

    print("\nRunning contextual dense retrieval...")

    for start in range(
        0,
        len(query_embeddings),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(query_embeddings)
        )

        batch_vectors = query_embeddings[start:end]

        # Both document and query vectors are normalized.
        # Dot product is equivalent to cosine similarity.
        scores_matrix = batch_vectors @ embeddings.T

        for local_index, scores in enumerate(scores_matrix):

            query_index = start + local_index

            top_indices = np.argpartition(
                scores,
                -min(TOP_K, len(scores))
            )[-min(TOP_K, len(scores)):]

            top_indices = top_indices[
                np.argsort(scores[top_indices])[::-1]
            ]

            for rank, doc_index in enumerate(
                top_indices,
                start=1
            ):

                results.append({
                    "query_id": query_ids[query_index],
                    "doc_id": doc_ids[int(doc_index)],
                    "rank": rank,
                    "score": float(scores[doc_index])
                })

        print(
            f"Processed queries: {end}/{len(query_embeddings)}"
        )

        del scores_matrix

    return results


# ============================================================
# 5. EXPORT TREC RUN
# ============================================================

def export_trec_run(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for item in results:

            file.write(
                f"{item['query_id']} "
                f"Q0 "
                f"{item['doc_id']} "
                f"{item['rank']} "
                f"{item['score']:.8f} "
                f"{SYSTEM_NAME}\n"
            )


# ============================================================
# 6. MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("DENSE CONTEXTUAL BIOLOGY DEV EVALUATION")
    print("=" * 60)

    # Load document embeddings
    print("\n[1] Loading document embeddings...")

    embeddings = np.load(
        EMBEDDINGS_PATH,
        mmap_mode="r"
    )

    doc_ids = load_metadata()

    if len(doc_ids) != embeddings.shape[0]:
        raise ValueError(
            "Metadata and embedding counts do not match."
        )

    if embeddings.shape[1] != 384:
        raise ValueError(
            "Unexpected embedding dimension."
        )

    print("Documents:", len(doc_ids))
    print("Embedding shape:", embeddings.shape)

    # Load contextual queries
    print("\n[2] Loading contextual queries...")

    queries = load_contextual_queries()

    print("Queries:", len(queries))

    # Load model
    print("\n[3] Loading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    # Retrieval
    print("\n[4] Running contextual retrieval...")

    results = retrieve_dense(
        model,
        embeddings,
        doc_ids,
        queries
    )

    # Export
    print("\n[5] Exporting TREC run...")

    export_trec_run(results)

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("DENSE CONTEXTUAL EVALUATION COMPLETED")
    print("=" * 60)

    print("Documents:", len(doc_ids))
    print("Queries:", len(queries))
    print("Top-K:", TOP_K)
    print("Results:", len(results))
    print(f"Total time: {total_time:.2f} seconds")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()