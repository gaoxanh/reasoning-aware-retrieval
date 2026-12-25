
import json
import os
import time
from pathlib import Path

from google import genai
from google.genai import types


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "rag_contextual_weighted_rrf_biology_dev.jsonl"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "rag_generated_answers_biology_dev.jsonl"
)

ERROR_FILE = (
    PROJECT_ROOT
    / "results"
    / "rag_generation_errors_biology_dev.jsonl"
)

MODEL_NAME = "gemini-2.5-flash"
TEMPERATURE = 0.2
MAX_RETRIES = 3
RETRY_DELAY = 5


# ============================================================
# GEMINI CLIENT
# ============================================================

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise EnvironmentError(
        "GEMINI_API_KEY not found. "
        "Run: call gemini_key_loader.bat"
    )

client = genai.Client(api_key=api_key)


# ============================================================
# PROMPT BUILDER
# ============================================================

def build_prompt(record):

    query = record["query"]
    history = record.get("conversation_history", "")

    passages = record.get("retrieved_passages", [])

    evidence_blocks = []

    for passage in passages:
        evidence_blocks.append(
            f"""
[Document ID: {passage['doc_id']}]
[Retrieval rank: {passage['rank']}]

{passage['content']}
"""
        )

    evidence = "\n\n".join(evidence_blocks)

    prompt = f"""
You are a scientific question-answering assistant
specialized in Biology.

Your task is to answer the current user question using
ONLY the retrieved evidence provided below.

IMPORTANT RULES:

1. Use only information supported by the retrieved passages.
2. Do not invent facts or introduce unsupported external knowledge.
3. If the evidence is insufficient, explicitly state what
   cannot be determined from the available sources.
4. Answer the current question directly.
5. Use conversation history only to understand context
   and resolve references in the current question.
6. Do not answer previous questions unless needed to
   understand the current question.
7. Cite supporting documents using their exact document IDs.
8. Do not fabricate document IDs.
9. Write a clear, concise, scientifically accurate answer.
10. Do not mention that you are an AI model.

CONVERSATION HISTORY:
{history}

CURRENT QUESTION:
{query}

RETRIEVED EVIDENCE:
{evidence}

OUTPUT FORMAT:

Answer:
[Your answer]

Sources:
- [Exact document ID]
- [Exact document ID]

Only cite documents that actually support your answer.
"""

    return prompt


# ============================================================
# CHECKPOINT
# ============================================================

def load_completed_ids():

    completed = set()

    if not OUTPUT_FILE.exists():
        return completed

    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:

        for line in f:

            try:
                record = json.loads(line)

                if record.get("status") == "success":
                    completed.add(record["query_id"])

            except (json.JSONDecodeError, KeyError):
                continue

    return completed


# ============================================================
# GENERATION
# ============================================================

def generate_answer(record):

    prompt = build_prompt(record)

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=TEMPERATURE,
                    max_output_tokens=1200
                )
            )

            answer = response.text

            if not answer or not answer.strip():
                raise ValueError("Gemini returned an empty response.")

            return answer.strip()

        except Exception as error:

            last_error = error

            print(
                f"  Attempt {attempt}/{MAX_RETRIES} failed: "
                f"{type(error).__name__}: {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)

    raise RuntimeError(str(last_error))


# ============================================================
# MAIN
# ============================================================

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    records = []

    with open(INPUT_FILE, "r", encoding="utf-8") as f:

        for line in f:
            if line.strip():
                records.append(json.loads(line))

    completed_ids = load_completed_ids()

    pending = [
        record
        for record in records
        if record["query_id"] not in completed_ids
    ]

    print("=" * 60)
    print("IE212 - RAG ANSWER GENERATION")
    print("=" * 60)

    print("Model:", MODEL_NAME)
    print("Input records:", len(records))
    print("Already completed:", len(completed_ids))
    print("Pending queries:", len(pending))
    print("Temperature:", TEMPERATURE)

    if not pending:
        print("\nAll queries have already been generated.")
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    success_count = 0
    error_count = 0

    for index, record in enumerate(pending, start=1):

        qid = record["query_id"]

        print(
            f"\n[{index}/{len(pending)}] "
            f"Generating {qid}..."
        )

        try:

            answer = generate_answer(record)

            output_record = {
                "query_id": qid,
                "conversation_id": record["conversation_id"],
                "turn_id": record["turn_id"],
                "query": record["query"],
                "conversation_history": record.get(
                    "conversation_history", ""
                ),
                "generated_answer": answer,
                "reference_answer": record.get(
                    "reference_answer", ""
                ),
                "gold_doc_ids": record.get("gold_doc_ids", []),
                "retrieved_doc_ids": [
                    p["doc_id"]
                    for p in record.get("retrieved_passages", [])
                ],
                "model": MODEL_NAME,
                "temperature": TEMPERATURE,
                "status": "success"
            }

            # Save immediately after every successful query.
            with open(OUTPUT_FILE, "a", encoding="utf-8") as f:

                f.write(
                    json.dumps(
                        output_record,
                        ensure_ascii=False
                    ) + "\n"
                )

            success_count += 1

            print("  SUCCESS")
            print("  Answer preview:", answer[:250].replace("\n", " "))

        except Exception as error:

            error_record = {
                "query_id": qid,
                "error_type": type(error).__name__,
                "error": str(error),
                "status": "failed"
            }

            with open(ERROR_FILE, "a", encoding="utf-8") as f:

                f.write(
                    json.dumps(
                        error_record,
                        ensure_ascii=False
                    ) + "\n"
                )

            error_count += 1

            print("  FAILED:", error)

        # Small pause between API calls.
        time.sleep(1)

    print("\n" + "=" * 60)
    print("GENERATION SUMMARY")
    print("=" * 60)

    print("New successes:", success_count)
    print("New failures:", error_count)
    print("Total completed:", len(load_completed_ids()))
    print("Output:", OUTPUT_FILE)
    print("Errors:", ERROR_FILE)


if __name__ == "__main__":
    main()
