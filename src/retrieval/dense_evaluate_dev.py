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

BENCHMARK_PATH = Path(
    "reteco_data/track2_recor/biology/benchmark_dev.json"
)

OUTPUT_PATH = Path(
    "results/dense_biology_dev.run"
)

TOP_K = 100
BATCH_SIZE = 8
SYSTEM_NAME = "Dense_Biology"


# ============================================================
# 2. LOAD DOCUMENT METADATA
# ============================================================

def load_metadata():

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Support either a list or a dictionary containing documents
    if isinstance(metadata, dict):
        if "documents" in metadata:
            metadata = metadata["documents"]
        elif "metadata" in metadata:
            metadata = metadata["metadata"]
        else:
            raise ValueError(
                "Cannot identify document metadata structure."
            )

    doc_ids = []

    for item in metadata:
        if isinstance(item, dict):
            doc_id = item.get("doc_id")
        else:
            doc_id = item

        if not doc_id:
            raise ValueError("Metadata contains an invalid doc_id.")

        doc_ids.append(str(doc_id))

    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Duplicate doc_id detected in metadata.")

    return doc_ids


# ============================================================
# 3. LOAD DEVELOPMENT QUERIES
# ============================================================

def load_dev_queries():

    with open(BENCHMARK_PATH, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    queries = []

    for conversation in benchmark:

        conversation_id = conversation["id"]

        for turn in conversation["turns"]:

            query_id = (
                f"{conversation_id}_turn_{turn['turn_id']}"
            )

            query_text = turn["query"].strip()

            if not query_text:
                raise ValueError(
                    f"Empty query detected: {query_id}"
                )

            queries.append({
                "query_id": query_id,
                "query": query_text
            })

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

    print("\nEncoding queries...")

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

    print("\nRunning dense retrieval...")

    for start in range(0, len(query_embeddings), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(query_embeddings))

        batch_vectors = query_embeddings[start:end]

        # Embeddings are normalized, so dot product = cosine similarity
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

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        for item in results:

            line = (
                f"{item['query_id']} "
                f"Q0 "
                f"{item['doc_id']} "
                f"{item['rank']} "
                f"{item['score']:.8f} "
                f"{SYSTEM_NAME}\n"
            )

            file.write(line)


# ============================================================
# 6. MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("IE212 - DENSE BIOLOGY DEV EVALUATION")
    print("=" * 60)

    # Load embeddings using memory mapping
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
            f"Unexpected embedding dimension: {embeddings.shape[1]}"
        )

    print("Documents:", len(doc_ids))
    print("Embedding shape:", embeddings.shape)

    # Load queries
    print("\n[2] Loading development queries...")

    queries = load_dev_queries()

    print("Queries:", len(queries))

    # Load model
    print("\n[3] Loading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    # Retrieve
    print("\n[4] Running Dense Retrieval...")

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
    print("DENSE EVALUATION COMPLETED")
    print("=" * 60)

    print("Domain: biology")
    print("Documents:", len(doc_ids))
    print("Queries:", len(queries))
    print("Top-K:", TOP_K)
    print("Results:", len(results))
    print(f"Total time: {total_time:.2f} seconds")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()