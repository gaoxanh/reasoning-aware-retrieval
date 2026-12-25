import argparse
import csv
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path

try:
    from rouge_score import rouge_scorer
except ImportError:
    raise SystemExit("Missing dependency: pip install rouge-score")

try:
    from bert_score import score as bert_score
except ImportError:
    bert_score = None


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

EXPERIMENTS = {
    "Top-5": RESULTS / "rag_generated_answers_biology_dev.jsonl",
    "Top-20": RESULTS / "rag_generated_answers_biology_top20_dev.jsonl",
    "Top-50": RESULTS / "rag_generated_answers_biology_top50_dev.jsonl",
}

DOC_ID_PATTERN = re.compile(
    r"\[([^\[\]]+?\.txt)\]"
)


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}, line {line_no}: {exc}")
    return rows


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def extract_citations(answer):
    return set(DOC_ID_PATTERN.findall(str(answer or "")))


def safe_mean(values):
    values = [float(v) for v in values if v is not None]
    return statistics.mean(values) if values else None


def safe_median(values):
    values = [float(v) for v in values if v is not None]
    return statistics.median(values) if values else None


def evaluate_experiment(name, path, scorer, use_bertscore):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name} input: {path}\n"
            "Ensure the Top-5 baseline file is in results/."
        )

    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"{name} has no records.")

    by_id = {}
    for row in rows:
        qid = row.get("query_id")
        if not qid:
            raise ValueError(f"{name}: record without query_id.")
        if qid in by_id:
            raise ValueError(f"{name}: duplicate query_id: {qid}")
        if row.get("status", "success") != "success":
            continue
        by_id[qid] = row

    records = list(by_id.values())
    if not records:
        raise ValueError(f"{name}: no successful generation records.")

    ids = set(by_id)
    refs = [normalize_text(r.get("reference_answer")) for r in records]
    preds = [normalize_text(r.get("generated_answer")) for r in records]

    rouge_values = []
    per_query = []

    for row, reference, prediction in zip(records, refs, preds):
        rouge_l = scorer.score(reference, prediction)["rougeL"].fmeasure
        rouge_values.append(rouge_l)

        retrieved = set(row.get("retrieved_doc_ids", []))
        gold = set(row.get("gold_doc_ids", []))
        cited = extract_citations(prediction)

        # Citation precision: cited IDs that belong to this query's retrieved set.
        citation_precision = (
            len(cited & retrieved) / len(cited) if cited else 0.0
        )

        # Citation recall: gold documents actually cited by the generated answer.
        citation_recall = (
            len(cited & gold) / len(gold) if gold else None
        )

        # Evidence coverage: whether at least one gold document was retrieved.
        retrieval_hit = bool(gold & retrieved) if gold else None

        per_query.append({
            "query_id": row["query_id"],
            "experiment": name,
            "rouge_l": rouge_l,
            "citation_precision": citation_precision,
            "citation_recall_gold": citation_recall,
            "retrieval_gold_hit": retrieval_hit,
            "num_retrieved_docs": len(retrieved),
            "num_cited_docs": len(cited),
            "generation_latency_seconds": row.get(
                "generation_latency_seconds"
            ),
            "prompt_token_count": (row.get("token_usage") or {}).get(
                "prompt_token_count"
            ),
            "candidates_token_count": (row.get("token_usage") or {}).get(
                "candidates_token_count"
            ),
            "total_token_count": (row.get("token_usage") or {}).get(
                "total_token_count"
            ),
        })

    result = {
        "experiment": name,
        "input_file": str(path),
        "total_records": len(rows),
        "successful_records": len(records),
        "failed_or_non_success_records": len(rows) - len(records),
        "unique_query_ids": len(ids),
        "rouge_l": safe_mean(rouge_values),
        "citation_precision": safe_mean(
            [r["citation_precision"] for r in per_query]
        ),
        "citation_recall_gold": safe_mean(
            [r["citation_recall_gold"] for r in per_query]
        ),
        "retrieval_query_coverage": safe_mean(
            [
                1.0 if r["retrieval_gold_hit"] else 0.0
                for r in per_query
                if r["retrieval_gold_hit"] is not None
            ]
        ),
        "avg_generation_latency_seconds": safe_mean(
            [r["generation_latency_seconds"] for r in per_query]
        ),
        "median_generation_latency_seconds": safe_median(
            [r["generation_latency_seconds"] for r in per_query]
        ),
        "avg_prompt_tokens": safe_mean(
            [r["prompt_token_count"] for r in per_query]
        ),
        "avg_output_tokens": safe_mean(
            [r["candidates_token_count"] for r in per_query]
        ),
        "avg_total_tokens": safe_mean(
            [r["total_token_count"] for r in per_query]
        ),
        "total_tokens": sum(
            int(r["total_token_count"])
            for r in per_query
            if r["total_token_count"] is not None
        ),
        "per_query": per_query,
        "_predictions": preds,
        "_references": refs,
        "_ids": ids,
    }

    if use_bertscore:
        if bert_score is None:
            raise SystemExit(
                "BERTScore requested but package is missing. "
                "Run: pip install bert-score"
            )
        print(f"  Calculating BERTScore for {name}...")
        p, r, f1 = bert_score(
            preds,
            refs,
            lang="en",
            model_type="distilbert-base-uncased",
            verbose=False,
            rescale_with_baseline=False,
        )
        result["bertscore_precision"] = float(p.mean())
        result["bertscore_recall"] = float(r.mean())
        result["bertscore_f1"] = float(f1.mean())

    return result


def run_gemini_judge(all_results, output_dir):
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise SystemExit("Install Gemini SDK: pip install google-genai")

    api_key = __import__("os").environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY missing. Run: call gemini_key_loader.bat")

    client = genai.Client(api_key=api_key)
    model = "gemini-2.5-flash"
    judge_path = output_dir / "rag_llm_judge_per_query.jsonl"
    completed = set()

    if judge_path.exists():
        for row in load_jsonl(judge_path):
            completed.add((row["experiment"], row["query_id"]))

    for result in all_results:
        name = result["experiment"]
        source_path = EXPERIMENTS[name]
        source_rows = {
            row["query_id"]: row
            for row in load_jsonl(source_path)
            if row.get("status", "success") == "success"
        }

        for qid in sorted(source_rows):
            if (name, qid) in completed:
                continue

            row = source_rows[qid]
            evidence = (
                "Retrieved document IDs:\n"
                + "\n".join(row.get("retrieved_doc_ids", []))
            )

            prompt = f"""
You are evaluating a retrieval-augmented question answering system.
Score the answer using only the supplied question, reference answer,
and retrieved evidence text. The evidence supplied here contains document
IDs only, not document contents. Therefore, do not claim to verify factual
support from passage contents. Evaluate answer relevance and semantic
agreement with the reference only, and return faithfulness as null.

Question:
{row.get('query', '')}

Reference answer:
{row.get('reference_answer', '')}

Generated answer:
{row.get('generated_answer', '')}

{evidence}

Return JSON only with:
{{
  "answer_relevance": number from 1 to 5,
  "reference_alignment": number from 1 to 5,
  "faithfulness": null,
  "reason": "one concise sentence"
}}

Scoring:
1 = very poor, 2 = poor, 3 = partial, 4 = good, 5 = excellent.
Do not reward unsupported extra claims.
"""

            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        response_mime_type="application/json",
                    ),
                )
                judged = json.loads(response.text)
                output = {
                    "experiment": name,
                    "query_id": qid,
                    "model": model,
                    **judged,
                }
            except Exception as exc:
                output = {
                    "experiment": name,
                    "query_id": qid,
                    "model": model,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            with judge_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(output, ensure_ascii=False) + "\n")

            print(f"  LLM judge: {name} {qid}")
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Skip BERTScore calculation.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help=(
            "Run optional Gemini judging for answer relevance and "
            "reference alignment. This makes additional API calls."
        ),
    )
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    output_dir = RESULTS / "rag_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True,
    )

    all_results = []

    print("=" * 65)
    print("IE212 - RAG EVALUATION: TOP-5 vs TOP-20 vs TOP-50")
    print("=" * 65)

    for name, path in EXPERIMENTS.items():
        print(f"\nEvaluating {name}: {path.name}")
        result = evaluate_experiment(
            name,
            path,
            scorer,
            use_bertscore=not args.skip_bertscore,
        )
        all_results.append(result)

        print("  Successful:", result["successful_records"])
        print("  ROUGE-L:", round(result["rouge_l"], 4))
        if "bertscore_f1" in result:
            print("  BERTScore F1:", round(result["bertscore_f1"], 4))
        print(
            "  Citation precision:",
            round(result["citation_precision"], 4),
        )
        print(
            "  Citation recall (gold):",
            (
                round(result["citation_recall_gold"], 4)
                if result["citation_recall_gold"] is not None
                else None
            ),
        )

    # Ensure all experiments evaluate the same query set.
    common_ids = set.intersection(*(r["_ids"] for r in all_results))
    if any(r["_ids"] != common_ids for r in all_results):
        raise ValueError(
            "The three experiments do not contain the same successful "
            "query IDs. Resolve missing queries before comparing metrics."
        )

    summary = []
    all_detail_rows = []

    for result in all_results:
        summary_row = {
            k: v for k, v in result.items()
            if not k.startswith("_") and k != "per_query"
        }
        summary.append(summary_row)
        all_detail_rows.extend(result["per_query"])

    summary_json = output_dir / "rag_evaluation_summary.json"
    summary_csv = output_dir / "rag_evaluation_summary.csv"
    detail_csv = output_dir / "rag_evaluation_per_query.csv"

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    summary_fields = list(summary[0].keys())
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)

    detail_fields = list(all_detail_rows[0].keys())
    with detail_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(all_detail_rows)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    for row in summary:
        print(
            row["experiment"],
            "| ROUGE-L:", round(row["rouge_l"], 4),
            "| Citation P:", round(row["citation_precision"], 4),
            "| Citation R:", (
                round(row["citation_recall_gold"], 4)
                if row["citation_recall_gold"] is not None else "N/A"
            ),
            "| Avg tokens:", round(row["avg_total_tokens"] or 0, 1),
        )

    print("\nSaved:")
    print(summary_json)
    print(summary_csv)
    print(detail_csv)

    if args.llm_judge:
        print("\nStarting optional Gemini judge...")
        run_gemini_judge(all_results, output_dir)
        print("Saved:", output_dir / "rag_llm_judge_per_query.jsonl")

    print(
        "\nNote: Faithfulness is not computed by this offline evaluator. "
        "The optional judge also leaves faithfulness null because retrieved "
        "document contents are not included in the generation output. "
        "A proper faithfulness judge needs the actual evidence passages."
    )


if __name__ == "__main__":
    main()
