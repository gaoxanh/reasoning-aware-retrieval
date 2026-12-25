import json
from pathlib import Path
from collections import Counter

ROOT = Path("reteco_data/track2_recor")
DOMAINS = sorted(p.name for p in ROOT.iterdir() if p.is_dir())

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_jsonl(path):
    docs = {}
    errors = []
    duplicates = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                obj = json.loads(line)
                doc_id = obj.get("doc_id")

                if doc_id is None:
                    errors.append(f"Line {line_no}: missing doc_id")
                    continue

                if doc_id in docs:
                    duplicates.append(doc_id)

                docs[doc_id] = obj

            except Exception as e:
                errors.append(f"Line {line_no}: {e}")

    return docs, errors, duplicates

def extract_query_ids(data):
    ids = set()

    for conv in data:
        conv_id = str(conv.get("id", ""))

        for turn in conv.get("turns", []):
            turn_id = turn.get("turn_id")
            ids.add(f"{conv_id}_turn_{turn_id}")

    return ids

def extract_gold_docs(data):
    docs = set()

    for conv in data:
        for turn in conv.get("turns", []):
            docs.update(turn.get("gold_doc_ids", []))

    return docs

def read_qrels(path):
    query_ids = set()
    doc_ids = set()
    errors = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.strip().split()

            if len(parts) != 4:
                errors.append(f"Line {line_no}: expected 4 columns")
                continue

            qid, iteration, doc_id, relevance = parts
            query_ids.add(qid)
            doc_ids.add(doc_id)

    return query_ids, doc_ids, errors

print("=" * 70)
print("TRACK 2 RECoR INTEGRITY AUDIT")
print("=" * 70)

global_stats = Counter()

for domain in DOMAINS:
    folder = ROOT / domain

    print(f"\n[{domain}]")

    corpus, jsonl_errors, duplicates = load_jsonl(
        folder / "documents.jsonl"
    )

    train = load_json(folder / "benchmark_train.json")
    dev = load_json(folder / "benchmark_dev.json")

    train_qids = extract_query_ids(train)
    dev_qids = extract_query_ids(dev)

    train_gold = extract_gold_docs(train)
    dev_gold = extract_gold_docs(dev)

    qrels_train_qids, qrels_train_docs, train_qrels_errors = read_qrels(
        folder / "qrels_train.txt"
    )

    qrels_dev_qids, qrels_dev_docs, dev_qrels_errors = read_qrels(
        folder / "qrels_dev.txt"
    )

    corpus_ids = set(corpus.keys())

    train_missing_gold = train_gold - corpus_ids
    dev_missing_gold = dev_gold - corpus_ids

    train_missing_qrels_docs = qrels_train_docs - corpus_ids
    dev_missing_qrels_docs = qrels_dev_docs - corpus_ids

    train_missing_qids = train_qids - qrels_train_qids
    dev_missing_qids = dev_qids - qrels_dev_qids

    train_extra_qids = qrels_train_qids - train_qids
    dev_extra_qids = qrels_dev_qids - dev_qids

    overlap_conversations = {
        str(x.get("id")) for x in train
    } & {
        str(x.get("id")) for x in dev
    }

    print(f"Documents: {len(corpus_ids):,}")
    print(f"Duplicate doc_id: {len(duplicates)}")
    print(f"JSONL errors: {len(jsonl_errors)}")

    print(f"Train conversations: {len(train)}")
    print(f"Dev conversations: {len(dev)}")

    print(f"Train qrels missing gold docs: {len(train_missing_gold)}")
    print(f"Dev qrels missing gold docs: {len(dev_missing_gold)}")

    print(f"Train qrels missing corpus docs: {len(train_missing_qrels_docs)}")
    print(f"Dev qrels missing corpus docs: {len(dev_missing_qrels_docs)}")

    print(f"Train missing qrels query IDs: {len(train_missing_qids)}")
    print(f"Dev missing qrels query IDs: {len(dev_missing_qids)}")

    print(f"Train extra qrels query IDs: {len(train_extra_qids)}")
    print(f"Dev extra qrels query IDs: {len(dev_extra_qids)}")

    print(f"Train/Dev conversation ID overlap: {len(overlap_conversations)}")

    print(f"Train qrels format errors: {len(train_qrels_errors)}")
    print(f"Dev qrels format errors: {len(dev_qrels_errors)}")

    global_stats["documents"] += len(corpus_ids)
    global_stats["train"] += len(train)
    global_stats["dev"] += len(dev)
    global_stats["jsonl_errors"] += len(jsonl_errors)
    global_stats["duplicates"] += len(duplicates)
    global_stats["missing_gold"] += len(train_missing_gold) + len(dev_missing_gold)
    global_stats["missing_qrels_docs"] += len(train_missing_qrels_docs) + len(dev_missing_qrels_docs)
    global_stats["missing_qids"] += len(train_missing_qids) + len(dev_missing_qids)
    global_stats["extra_qids"] += len(train_extra_qids) + len(dev_extra_qids)
    global_stats["overlap"] += len(overlap_conversations)
    global_stats["qrels_errors"] += len(train_qrels_errors) + len(dev_qrels_errors)

print("\n" + "=" * 70)
print("GLOBAL SUMMARY")
print("=" * 70)

for key, value in global_stats.items():
    print(f"{key}: {value:,}")

print("\nAudit completed.")