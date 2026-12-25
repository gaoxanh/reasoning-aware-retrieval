import argparse, json, os, time
from pathlib import Path
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CONFIGS = {
    "Top-5": (RESULTS / "rag_contextual_weighted_rrf_biology_dev.jsonl",
              RESULTS / "rag_generated_answers_biology_dev.jsonl"),
    "Top-20": (RESULTS / "rag_contextual_weighted_rrf_biology_top20_dev.jsonl",
               RESULTS / "rag_generated_answers_biology_top20_dev.jsonl"),
    "Top-50": (RESULTS / "rag_contextual_weighted_rrf_biology_top50_dev.jsonl",
               RESULTS / "rag_generated_answers_biology_top50_dev.jsonl"),
}
MODEL = "gemini-2.5-flash"

def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def index_rows(rows, path, success_only=False):
    out = {}
    for row in rows:
        qid = row.get("query_id")
        if not qid:
            raise ValueError(f"Missing query_id in {path}")
        if success_only and row.get("status", "success") != "success":
            continue
        if qid in out:
            raise ValueError(f"Duplicate query_id {qid} in {path}")
        out[qid] = row
    return out

def make_prompt(qid, config, answer, context):
    blocks = []
    for p in context.get("retrieved_passages", []):
        blocks.append(
            f"[Document ID: {p.get('doc_id','')}]\n"
            f"[Rank: {p.get('rank','')}]\n{p.get('content','')}"
        )
    evidence = "\n\n".join(blocks)
    return f"""
You are a strict evaluator of factual faithfulness in a Biology RAG system.
Evaluate the generated answer using ONLY the retrieved evidence below.

Query ID: {qid}
Configuration: {config}
Question: {answer.get('query','')}
Conversation history: {answer.get('conversation_history','')}
Generated answer:
{answer.get('generated_answer','')}

Retrieved evidence:
{evidence}

Rules:
- Split the answer into atomic factual claims.
- supported = directly or clearly entailed by evidence.
- contradicted = explicitly conflicts with evidence.
- unsupported = factual but not established by evidence.
- Ignore headings, opinions, and non-factual wording.
- Do not use outside knowledge.
- A citation alone is not proof; inspect passage content.
- Cite exact document IDs that support or contradict each claim.
- Be conservative.
- If answer explicitly abstains due to insufficient evidence, use claims=[]
  and abstained=true.
- If no factual claims, use claims=[].

Return JSON only:
{{
 "query_id":"{qid}",
 "configuration":"{config}",
 "abstained":false,
 "claims":[
  {{
   "claim":"atomic factual claim",
   "verdict":"supported",
   "evidence_doc_ids":["exact/document_id.txt"],
   "reason":"short evidence-based reason"
  }}
 ],
 "overall_assessment":"one concise sentence"
}}
Allowed verdicts: supported, contradicted, unsupported.
"""

def load_done(path):
    done = set()
    if path.exists():
        for row in read_jsonl(path):
            if row.get("status") == "success":
                done.add((row.get("configuration"), row.get("query_id")))
    return done

def judge(client, prompt):
    last = None
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    max_output_tokens=3000,
                ),
            )
            if not response.text:
                raise ValueError("Empty Gemini response")
            return json.loads(response.text)
        except Exception as exc:
            last = exc
            print(f"  Attempt {attempt}/3 failed: {type(exc).__name__}: {exc}")
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(str(last))

def claim_metrics(claims):
    factual = [c for c in claims if c.get("verdict") in
               ("supported", "contradicted", "unsupported")]
    supported = sum(c["verdict"] == "supported" for c in factual)
    contradicted = sum(c["verdict"] == "contradicted" for c in factual)
    unsupported = sum(c["verdict"] == "unsupported" for c in factual)
    n = len(factual)
    return {
        "factual_claim_count": n,
        "supported_claim_count": supported,
        "contradicted_claim_count": contradicted,
        "unsupported_claim_count": unsupported,
        "faithfulness_score": supported / n if n else None,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0,
                        help="First N common queries; 0 means all.")
    parser.add_argument("--config", choices=["Top-5","Top-20","Top-50","all"],
                        default="all")
    args = parser.parse_args()

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise EnvironmentError("GEMINI_API_KEY missing. Run call gemini_key_loader.bat")
    client = genai.Client(api_key=key)

    outdir = RESULTS / "rag_evaluation"
    outdir.mkdir(parents=True, exist_ok=True)
    output = outdir / "rag_faithfulness_per_query.jsonl"
    errors = outdir / "rag_faithfulness_errors.jsonl"

    names = list(CONFIGS) if args.config == "all" else [args.config]
    data = {}
    for name in names:
        context_path, answer_path = CONFIGS[name]
        contexts = index_rows(read_jsonl(context_path), context_path)
        answers = index_rows(read_jsonl(answer_path), answer_path, True)
        missing = set(answers) - set(contexts)
        if missing:
            raise ValueError(f"{name}: answers missing contexts: {sorted(missing)[:10]}")
        data[name] = (contexts, answers)
        print(f"{name}: {len(answers)} answers matched to contexts")

    common = set.intersection(*(set(data[n][1]) for n in names))
    qids = sorted(common)
    if args.limit:
        qids = qids[:args.limit]

    done = load_done(output)
    tasks = [(name, qid) for qid in qids for name in names
             if (name, qid) not in done]

    print("=" * 60)
    print("RAG FAITHFULNESS EVALUATION")
    print("Model:", MODEL)
    print("Queries:", len(qids), "| Configurations:", names)
    print("Pending API calls:", len(tasks))
    print("Pilot suggestion: run --limit 5 first.")
    print("=" * 60)

    successes = failures = 0
    for i, (name, qid) in enumerate(tasks, 1):
        contexts, answers = data[name]
        print(f"\n[{i}/{len(tasks)}] {name} - {qid}")
        try:
            result = judge(
                client,
                make_prompt(qid, name, answers[qid], contexts[qid])
            )
            if result.get("query_id") != qid:
                raise ValueError("Mismatched query_id from evaluator")
            claims = result.get("claims", [])
            for c in claims:
                if c.get("verdict") not in ("supported","contradicted","unsupported"):
                    raise ValueError(f"Invalid verdict: {c.get('verdict')}")
            record = {
                "query_id": qid, "configuration": name, "model": MODEL,
                "abstained": bool(result.get("abstained", False)),
                **claim_metrics(claims),
                "claims": claims,
                "overall_assessment": result.get("overall_assessment", ""),
                "status": "success",
            }
            with output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            successes += 1
            print("  SUCCESS | factual claims:", record["factual_claim_count"],
                  "| faithfulness:", record["faithfulness_score"])
        except Exception as exc:
            record = {
                "query_id": qid, "configuration": name,
                "error_type": type(exc).__name__, "error": str(exc),
                "status": "failed",
            }
            with errors.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            failures += 1
            print("  FAILED:", exc)
        time.sleep(1)

    print("\nRUN SUMMARY")
    print("New successes:", successes, "| New failures:", failures)
    print("Output:", output)
    print("Errors:", errors)
    print("Faithfulness = supported factual claims / all evaluated factual claims.")

if __name__ == "__main__":
    main()
