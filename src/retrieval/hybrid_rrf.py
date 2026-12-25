from pathlib import Path
from collections import defaultdict
import time


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BM25_RUN = PROJECT_ROOT / "results" / "bm25_biology_dev.run"
DENSE_RUN = PROJECT_ROOT / "results" / "dense_biology_dev.run"

OUTPUT_RUN = PROJECT_ROOT / "results" / "hybrid_biology_dev.run"

RRF_K = 60
TOP_K = 100


# ============================================================
# 2. LOAD TREC RUN
# ============================================================

def load_run(path):

    run = defaultdict(dict)

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) < 6:
                continue

            query_id = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])

            run[query_id][doc_id] = rank

    return dict(run)


# ============================================================
# 3. RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(bm25_run, dense_run):

    hybrid_results = []

    all_query_ids = sorted(
        set(bm25_run.keys()) | set(dense_run.keys())
    )

    for query_id in all_query_ids:

        bm25_docs = bm25_run.get(query_id, {})
        dense_docs = dense_run.get(query_id, {})

        all_doc_ids = set(bm25_docs) | set(dense_docs)

        fused_scores = {}

        for doc_id in all_doc_ids:

            score = 0.0

            if doc_id in bm25_docs:
                score += 1.0 / (
                    RRF_K + bm25_docs[doc_id]
                )

            if doc_id in dense_docs:
                score += 1.0 / (
                    RRF_K + dense_docs[doc_id]
                )

            fused_scores[doc_id] = score

        ranked_docs = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0])
        )[:TOP_K]

        for rank, (doc_id, score) in enumerate(
            ranked_docs,
            start=1
        ):

            hybrid_results.append({
                "query_id": query_id,
                "doc_id": doc_id,
                "rank": rank,
                "score": score
            })

    return hybrid_results


# ============================================================
# 4. EXPORT TREC RUN
# ============================================================

def export_trec_run(results):

    OUTPUT_RUN.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_RUN, "w", encoding="utf-8") as file:

        for item in results:

            line = (
                f"{item['query_id']} "
                f"Q0 "
                f"{item['doc_id']} "
                f"{item['rank']} "
                f"{item['score']:.8f} "
                f"Hybrid_RRF\n"
            )

            file.write(line)


# ============================================================
# 5. MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("IE212 - HYBRID RETRIEVAL USING RRF")
    print("=" * 60)

    print("\n[1] Loading BM25 run...")
    bm25_run = load_run(BM25_RUN)

    print("BM25 queries:", len(bm25_run))

    print("\n[2] Loading Dense run...")
    dense_run = load_run(DENSE_RUN)

    print("Dense queries:", len(dense_run))

    if set(bm25_run) != set(dense_run):
        raise ValueError(
            "BM25 and Dense query IDs do not match."
        )

    print("\n[3] Applying Reciprocal Rank Fusion...")

    results = reciprocal_rank_fusion(
        bm25_run,
        dense_run
    )

    print("Hybrid results:", len(results))

    print("\n[4] Exporting TREC run...")

    export_trec_run(results)

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("HYBRID RRF COMPLETED")
    print("=" * 60)

    print("Queries:", len(bm25_run))
    print("RRF K:", RRF_K)
    print("Top-K:", TOP_K)
    print("Results:", len(results))
    print(f"Execution time: {total_time:.2f} seconds")
    print("Output:", OUTPUT_RUN)


if __name__ == "__main__":
    main()