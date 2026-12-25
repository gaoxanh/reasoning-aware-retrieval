import json
from pathlib import Path

INPUT = Path("results/rag_contextual_weighted_rrf_biology_top50_dev.jsonl")
OUTPUT = Path("results/rag_contextual_weighted_rrf_biology_top20_dev.jsonl")

TOP_K = 20

count = 0
passage_counts = {}

with INPUT.open("r", encoding="utf-8") as fin, \
     OUTPUT.open("w", encoding="utf-8") as fout:

    for line in fin:
        record = json.loads(line)

        # Cắt Top-20, giữ nguyên các metadata và thứ tự xếp hạng
        record["retrieved_passages"] = record["retrieved_passages"][:TOP_K]

        passage_count = len(record["retrieved_passages"])
        passage_counts[passage_count] = passage_counts.get(passage_count, 0) + 1

        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        count += 1

print("=" * 55)
print("TOP-20 CONTEXT BUILD SUMMARY")
print("=" * 55)
print(f"Queries written: {count}")
print(f"Passages per query: {passage_counts}")
print(f"Output: {OUTPUT}")