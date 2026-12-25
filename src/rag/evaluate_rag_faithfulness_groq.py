
import json
import os
import time
from pathlib import Path

from groq import Groq


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
EVALUATION_DIR = RESULTS_DIR / "rag_evaluation"

MODEL_NAME = "openai/gpt-oss-120b"

TEMPERATURE = 0
MAX_RETRIES = 3
RETRY_DELAY = 5
MAX_COMPLETION_TOKENS = 2500

EXPERIMENTS = {
    "Top-5": {
        "context": RESULTS_DIR / "rag_contextual_weighted_rrf_biology_dev.jsonl",
        "answers": RESULTS_DIR / "rag_generated_answers_biology_dev.jsonl",
    },
    "Top-20": {
        "context": RESULTS_DIR / "rag_contextual_weighted_rrf_biology_top20_dev.jsonl",
        "answers": RESULTS_DIR / "rag_generated_answers_biology_top20_dev.jsonl",
    },
    "Top-50": {
        "context": RESULTS_DIR / "rag_contextual_weighted_rrf_biology_top50_dev.jsonl",
        "answers": RESULTS_DIR / "rag_generated_answers_biology_top50_dev.jsonl",
    },
}

OUTPUT_FILE = (
    EVALUATION_DIR / "rag_faithfulness_groq_per_query.jsonl"
)

ERROR_FILE = (
    EVALUATION_DIR / "rag_faithfulness_groq_errors.jsonl"
)


# ============================================================
# GROQ CLIENT
# ============================================================

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise EnvironmentError(
        "GROQ_API_KEY not found. "
        "Run: call groq_key_loader.bat"
    )

client = Groq(api_key=api_key)


# ============================================================
# FILE HELPERS
# ============================================================

def load_jsonl(path):
    records = []

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}: {error}"
                )

    return records


def load_completed_ids():
    completed = set()

    if not OUTPUT_FILE.exists():
        return completed

    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)

                if record.get("status") == "success":
                    key = (
                        record["experiment"],
                        record["query_id"]
                    )
                    completed.add(key)

            except (json.JSONDecodeError, KeyError):
                continue

    return completed


def save_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# ============================================================
# JUDGE PROMPT
# ============================================================

def build_prompt(context_record, answer_record):

    query = answer_record.get("query", "")
    history = answer_record.get("conversation_history", "")
    answer = answer_record.get("generated_answer", "")

    passages = context_record.get("retrieved_passages", [])

    evidence_blocks = []

    for passage in passages:
        evidence_blocks.append(
            f"""
Document ID: {passage.get("doc_id", "")}

{passage.get("content", "")}
"""
        )

    evidence = "\n\n".join(evidence_blocks)

    return f"""
You are an independent evaluator for a scientific
Retrieval-Augmented Generation system in Biology.

Your task is to evaluate the factual faithfulness of
a generated answer using ONLY the retrieved evidence.

Do not use external knowledge to decide whether a claim
is supported.

CONVERSATION HISTORY:
{history}

CURRENT QUESTION:
{query}

GENERATED ANSWER:
{answer}

RETRIEVED EVIDENCE:
{evidence}

EVALUATION RULES:

1. Identify each distinct factual claim in the generated answer.

2. Evaluate each claim against the retrieved evidence.

3. Assign exactly one verdict:

   - supported:
     The evidence explicitly supports the claim or provides
     sufficient information to reasonably derive it.

   - contradicted:
     The evidence explicitly conflicts with the claim.

   - unsupported:
     The evidence does not provide sufficient support
     for the claim.

4. Do not mark a claim as supported merely because it
   is scientifically plausible or generally true.

5. Ignore non-factual conversational phrases.

6. If the answer explicitly abstains because evidence
   is insufficient, do not invent factual claims.

7. If the answer contains no factual claims, return
   an empty claims list.

8. Keep each claim concise and preserve its meaning.

OUTPUT REQUIREMENTS:

Return ONLY valid JSON. Do not use Markdown fences.

Use exactly this structure:

{{
  "claims": [
    {{
      "claim": "A concise factual claim",
      "verdict": "supported",
      "evidence_doc_ids": ["document_id.txt"],
      "reason": "Brief explanation based on evidence"
    }}
  ],
  "abstention": false,
  "overall_reason": "Brief overall evaluation"
}}

The verdict must be one of:
supported, contradicted, unsupported.

evidence_doc_ids must contain only IDs from the retrieved
passages. Use an empty list if no passage supports the claim.

Set abstention to true only when the answer explicitly
declines to answer due to insufficient evidence.
"""


# ============================================================
# GROQ EVALUATION
# ============================================================

def evaluate_one(context_record, answer_record):

    prompt = build_prompt(context_record, answer_record)

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=TEMPERATURE,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                response_format={"type": "json_object"}
            )

            content = response.choices[0].message.content

            if not content:
                raise ValueError("Groq returned empty content.")

            result = json.loads(content)

            if not isinstance(result.get("claims"), list):
                raise ValueError("Invalid claims field.")

            valid_verdicts = {
                "supported",
                "contradicted",
                "unsupported"
            }

            for claim in result["claims"]:
                if claim.get("verdict") not in valid_verdicts:
                    raise ValueError(
                        f"Invalid verdict: {claim.get('verdict')}"
                    )

            claims = result["claims"]

            supported = sum(
                c["verdict"] == "supported" for c in claims
            )

            contradicted = sum(
                c["verdict"] == "contradicted" for c in claims
            )

            unsupported = sum(
                c["verdict"] == "unsupported" for c in claims
            )

            total = len(claims)

            faithfulness_score = (
                supported / total if total > 0 else None
            )

            return {
                "claims": claims,
                "total_claims": total,
                "supported_claims": supported,
                "contradicted_claims": contradicted,
                "unsupported_claims": unsupported,
                "faithfulness_score": faithfulness_score,
                "abstention": bool(result.get("abstention", False)),
                "overall_reason": result.get("overall_reason", ""),
                "model": response.model,
                "usage": (
                    response.usage.model_dump()
                    if response.usage else None
                )
            }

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

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    completed = load_completed_ids()

    print("=" * 65)
    print("IE212 - GROQ RAG FAITHFULNESS EVALUATION")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Temperature:", TEMPERATURE)

    success_count = 0
    error_count = 0
    total_records = 0

    for experiment, files in EXPERIMENTS.items():

        print("\n" + "-" * 65)
        print("Experiment:", experiment)
        print("-" * 65)

        context_records = load_jsonl(files["context"])
        answer_records = load_jsonl(files["answers"])

        context_map = {
            record["query_id"]: record
            for record in context_records
        }

        print("Context records:", len(context_records))
        print("Answer records:", len(answer_records))

        for index, answer_record in enumerate(answer_records, 1):

            qid = answer_record["query_id"]
            key = (experiment, qid)

            if key in completed:
                continue

            total_records += 1

            print(
                f"\n[{index}/{len(answer_records)}] "
                f"{experiment} - {qid}"
            )

            try:

                if answer_record.get("status") != "success":
                    raise ValueError(
                        "Answer record is not successful."
                    )

                if qid not in context_map:
                    raise KeyError(
                        f"Context not found for query_id: {qid}"
                    )

                context_record = context_map[qid]

                result = evaluate_one(
                    context_record,
                    answer_record
                )

                output_record = {
                    "experiment": experiment,
                    "query_id": qid,
                    "generated_answer": answer_record.get(
                        "generated_answer", ""
                    ),
                    **result,
                    "status": "success"
                }

                save_jsonl(OUTPUT_FILE, output_record)

                success_count += 1

                print(
                    "  Faithfulness:",
                    result["faithfulness_score"]
                )

                print(
                    "  Claims:",
                    result["total_claims"],
                    "| Supported:",
                    result["supported_claims"],
                    "| Contradicted:",
                    result["contradicted_claims"],
                    "| Unsupported:",
                    result["unsupported_claims"]
                )

            except Exception as error:

                error_record = {
                    "experiment": experiment,
                    "query_id": qid,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "status": "failed"
                }

                save_jsonl(ERROR_FILE, error_record)

                error_count += 1

                print("  FAILED:", error)

    print("\n" + "=" * 65)
    print("GROQ EVALUATION FINISHED")
    print("=" * 65)

    print("New records processed:", total_records)
    print("Successful:", success_count)
    print("Failed:", error_count)
    print("Output:", OUTPUT_FILE)
    print("Errors:", ERROR_FILE)

    print("\nCompleted evaluation records:")
    print(len(load_completed_ids()))


if __name__ == "__main__":
    main()
