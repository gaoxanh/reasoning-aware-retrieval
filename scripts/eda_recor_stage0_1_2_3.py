from pathlib import Path
import json, statistics, collections, csv

ROOT = Path(r"D:\IE212\IE212-RAG\reteco_data\track2_recor")
OUT = ROOT.parent
DOMAINS = ["biology", "drones", "earth_science", "economics", "hardware", "law", "medicalsciences", "politics", "psychology", "robotics", "sustainable_living"]


def pct(values, p):
    if not values: return 0
    s = sorted(values)
    idx = (len(s)-1)*p/100
    lo, hi = int(idx), min(int(idx)+1, len(s)-1)
    return s[lo] + (s[hi]-s[lo])*(idx-lo)


def statline(values):
    if not values: return "n=0"
    return (f"n={len(values)} min={min(values)} max={max(values)} mean={statistics.mean(values):.2f} "
            f"median={statistics.median(values):.2f} p90={pct(values,90):.2f} p95={pct(values,95):.2f}")


def read_jsonl(path):
    records, bad = [], 0
    if not path.exists(): return records, bad
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try: records.append(json.loads(line))
            except Exception: bad += 1
    return records, bad


def read_json(path):
    if not path.exists(): return []
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, list) else []


def qrels_stats(path):
    rows, malformed, qids, docs, per_qid = 0, 0, set(), set(), collections.Counter()
    pairs = set(); duplicate_pairs = 0
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 4:
                    malformed += 1; continue
                qid, _, docid, rel = parts
                rows += 1; qids.add(qid); docs.add(docid); per_qid[qid] += 1
                pair=(qid,docid)
                if pair in pairs: duplicate_pairs += 1
                pairs.add(pair)
    return rows, malformed, len(qids), len(docs), len(pairs), duplicate_pairs, list(per_qid.values())


def main():
    lines = ["RETECO RECOR — Preliminary EDA (Stage 0.1.2.3)", f"Root: {ROOT}", "READ-ONLY: source data is not modified.", ""]
    domain_rows=[]
    all_doc_words=[]; all_doc_chars=[]; all_query_words=[]; all_query_chars=[]; all_answer_words=[]; all_answer_chars=[]
    all_turns_per_conv=[]; all_gold_per_turn=[]; all_qrels_per_query=[]
    totals=collections.Counter()

    for d in DOMAINS:
        base=ROOT/d
        lines += ["="*90, f"DOMAIN: {d}"]
        docs, bad_docs=read_jsonl(base/"documents.jsonl")
        doc_words=[]; doc_chars=[]
        for x in docs:
            content=x.get("content", "") if isinstance(x,dict) else ""
            doc_words.append(len(str(content).split())); doc_chars.append(len(str(content)))
        lines.append(f"Documents: {len(docs)} | malformed JSON lines: {bad_docs}")
        lines.append(f"Document content words: {statline(doc_words)}")
        lines.append(f"Document content chars: {statline(doc_chars)}")
        all_doc_words.extend(doc_words); all_doc_chars.extend(doc_chars)

        domain_turns=0; domain_convs=0; turn_counts=[]; gold_counts=[]
        for split in ("train","dev"):
            records=read_json(base/f"benchmark_{split}.json")
            domain_convs += len(records); totals[f"{split}_conversations"] += len(records)
            split_turns=0
            for rec in records:
                turns=rec.get("turns",[]) if isinstance(rec,dict) else []
                if not isinstance(turns,list): turns=[]
                turn_counts.append(len(turns)); all_turns_per_conv.append(len(turns)); split_turns += len(turns)
                for t in turns:
                    if not isinstance(t,dict): continue
                    q=str(t.get("query", "")); a=str(t.get("answer", t.get("original_answer", "")))
                    qwords=len(q.split()); awords=len(a.split())
                    all_query_words.append(qwords); all_query_chars.append(len(q))
                    all_answer_words.append(awords); all_answer_chars.append(len(a))
                    gd=t.get("gold_doc_ids",[]); gc=len(gd) if isinstance(gd,list) else 0
                    all_gold_per_turn.append(gc); gold_counts.append(gc)
            domain_turns += split_turns; totals[f"{split}_turns"] += split_turns
            lines.append(f"Benchmark {split}: conversations={len(records)} turns={split_turns}")
        lines.append(f"Turns/conversation (all records across splits): {statline(turn_counts)}")
        lines.append(f"Gold documents/turn (direct benchmark gold_doc_ids): {statline(gold_counts)}")

        for split in ("train","dev"):
            q=qrels_stats(base/f"qrels_{split}.txt")
            lines.append(f"Qrels {split}: rows={q[0]} malformed={q[1]} qids={q[2]} docs={q[3]} unique_pairs={q[4]} duplicate_pairs={q[5]}")
            lines.append(f"Judgments/query {split}: {statline(q[6])}")
            all_qrels_per_query.extend(q[6]); totals[f"{split}_qrels_rows"] += q[0]

        domain_rows.append([d,len(docs),bad_docs,domain_convs,domain_turns])
        totals["documents"] += len(docs); totals["malformed_doc_lines"] += bad_docs

    lines += ["", "="*90, "AGGREGATE EDA", ""]
    lines.append(f"Total documents: {totals['documents']}")
    lines.append(f"Total malformed document lines: {totals['malformed_doc_lines']}")
    lines.append(f"Train conversations / turns / qrels rows: {totals['train_conversations']} / {totals['train_turns']} / {totals['train_qrels_rows']}")
    lines.append(f"Dev conversations / turns / qrels rows: {totals['dev_conversations']} / {totals['dev_turns']} / {totals['dev_qrels_rows']}")
    lines.append(f"Document words: {statline(all_doc_words)}")
    lines.append(f"Document chars: {statline(all_doc_chars)}")
    lines.append(f"Query words: {statline(all_query_words)}")
    lines.append(f"Query chars: {statline(all_query_chars)}")
    lines.append(f"Answer words: {statline(all_answer_words)}")
    lines.append(f"Answer chars: {statline(all_answer_chars)}")
    lines.append(f"Turns/conversation: {statline(all_turns_per_conv)}")
    lines.append(f"Gold docs/turn: {statline(all_gold_per_turn)}")
    lines.append(f"Qrels judgments/query: {statline(all_qrels_per_query)}")
    lines += ["", "DOMAIN SUMMARY CSV: domain,documents,malformed_doc_lines,conversations,turns"]
    for r in domain_rows: lines.append(",".join(map(str,r)))
    lines += ["", "Interpretation note: this is descriptive/preliminary EDA; it does not infer retrieval difficulty, answer quality, or temporal validity.", "END"]

    report=OUT/"RETECO_stage0_1_2_3_preliminary_eda.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    csvfile=OUT/"RETECO_stage0_1_2_3_domain_summary.csv"
    with csvfile.open("w", newline="", encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["domain","documents","malformed_doc_lines","conversations","turns"]); w.writerows(domain_rows)
    print("EDA completed.")
    print(f"Report: {report}")
    print(f"CSV: {csvfile}")

if __name__ == "__main__": main()
