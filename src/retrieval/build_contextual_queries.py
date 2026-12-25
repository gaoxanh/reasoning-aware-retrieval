import json
from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

BENCHMARK_PATH = Path(
    "reteco_data/track2_recor/biology/benchmark_dev.json"
)

OUTPUT_PATH = Path(
    "results/contextual_biology_dev.json"
)


# ============================================================
# 2. BUILD CONTEXTUAL QUERIES
# ============================================================

def build_contextual_queries():

    with open(
        BENCHMARK_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        benchmark = json.load(file)

    contextual_queries = []

    for conversation in benchmark:

        conversation_id = conversation["id"]

        for turn in conversation["turns"]:

            turn_id = turn["turn_id"]

            query = turn["query"].strip()

            history = turn.get(
                "conversation_history",
                ""
            ).strip()

            query_id = f"{conversation_id}_turn_{turn_id}"

            # Turn 1: no previous conversation
            if (
                not history
                or history.lower() == "no previous conversation."
            ):

                contextual_query = query

            else:

                contextual_query = (
                    f"{query}\n"
                    f"Conversation context: {history}"
                )

            contextual_queries.append({

                "query_id": query_id,

                "original_query": query,

                "conversation_history": history,

                "contextual_query": contextual_query

            })

    return contextual_queries


# ============================================================
# 3. SAVE OUTPUT
# ============================================================

def main():

    print("=" * 60)
    print("BUILD CONTEXTUAL QUERIES")
    print("=" * 60)

    queries = build_contextual_queries()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            queries,
            file,
            ensure_ascii=False,
            indent=4
        )

    contextual_count = sum(
        1
        for item in queries
        if item["conversation_history"]
        and item["conversation_history"].lower()
        != "no previous conversation."
    )

    print("Total queries:", len(queries))
    print("Queries with context:", contextual_count)
    print("Queries without context:", len(queries) - contextual_count)

    print("\nSample query:")

    sample = next(
        (
            item for item in queries
            if item["query_id"] == "2_turn_3"
        ),
        None
    )

    if sample:
        print("QID:", sample["query_id"])
        print("Original:", sample["original_query"])
        print("Contextual query:")
        print(sample["contextual_query"])

    print("\nOutput:", OUTPUT_PATH)
    print("\nCompleted.")


if __name__ == "__main__":
    main()