#!/usr/bin/env python3
"""
RETECO Track2 RECOR — Stage 2.2 Referential Integrity Audit
READ-ONLY audit. No raw files are modified.
"""
import json, os, collections, re
from pathlib import Path

ROOT = Path(r"D:\IE212\IE212-RAG\reteco_data\track2_recor")
OUT = ROOT.parent / "RETECO_stage2_2_integrity_audit.txt"
DOMAINS = ["biology","drones","earth_science","economics","hardware","law","medicalsciences","politics","psychology","robotics","sustainable_living"]

def load_json(path):
    with open(path, "r", encoding="utf-8") as f: return json.load(f)

def read_docs(path):
    docs, malformed = {}, []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            try:
                x=json.loads(line)
                if isinstance(x,dict) and "doc_id" in x:
                    did=str(x["doc_id"])
                    docs.setdefault(did, x)
                else: malformed.append((ln,"record missing doc_id"))
            except Exception as e: malformed.append((ln,str(e)))
    return docs, malformed

def read_qrels(path):
    rows, malformed = [], []
    with open(path, "r", encoding="utf-8") as f:
        for ln,line in enumerate(f,1):
            line=line.rstrip("\r\n")
            if not line.strip(): continue
            parts=line.split("\t")
            if len(parts)!=4:
                malformed.append((ln,line)); continue
            rows.append((parts[0],parts[1],parts[2],parts[3],ln))
    return rows, malformed

def benchmark_records(path):
    data=load_json(path)
    return data if isinstance(data,list) else []

def collect_turns(records):
    b_ids=set(); q_ids=set(); gold=set(); missing_gold_turns=0; turn_count=0
    duplicate_ids=[]; seen=set()
    for rec in records:
        rid=str(rec.get("id",""))
        if rid in seen: duplicate_ids.append(rid)
        seen.add(rid); b_ids.add(rid)
        turns=rec.get("turns",[])
        if not isinstance(turns,list): continue
        for t in turns:
            turn_count += 1
            tid=t.get("turn_id")
            qid=f"{rid}_turn_{tid}"
            q_ids.add(qid)
            g=t.get("gold_doc_ids")
            if isinstance(g,list):
                gold.update(str(x) for x in g if x is not None)
            elif g is None:
                missing_gold_turns += 1
    return b_ids,q_ids,gold,turn_count,missing_gold_turns,duplicate_ids

def main():
    lines=[]
    lines.append("RETECO RECOR — Stage 2.2 Referential Integrity Audit")
    lines.append(f"Root: {ROOT}")
    lines.append("READ-ONLY: source data will not be modified.")
    global_docs=collections.Counter()
    for domain in DOMAINS:
        dpath=ROOT/domain
        lines += ["", "="*90, f"DOMAIN: {domain}"]
        train=benchmark_records(dpath/"benchmark_train.json")
        dev=benchmark_records(dpath/"benchmark_dev.json")
        tr_b,tr_q,tr_g,tr_turns,tr_missing,tr_dup=collect_turns(train)
        dv_b,dv_q,dv_g,dv_turns,dv_missing,dv_dup=collect_turns(dev)
        docs,doc_bad=read_docs(dpath/"documents.jsonl")
        global_docs.update(docs.keys())
        lines.append(f"Benchmark records train/dev: {len(train)} / {len(dev)}")
        lines.append(f"Turns train/dev: {tr_turns} / {dv_turns}")
        lines.append(f"Train duplicate benchmark IDs: {tr_dup}")
        lines.append(f"Dev duplicate benchmark IDs: {dv_dup}")
        lines.append(f"Turns without direct gold_doc_ids (train/dev): {tr_missing} / {dv_missing}")
        lines.append(f"Documents parsed: {len(docs)} | malformed: {len(doc_bad)}")
        if doc_bad[:10]: lines.append("Malformed doc lines (first 10): "+repr(doc_bad[:10]))
        doc_ids=set(docs.keys())
        lines.append(f"Duplicate doc_id within file: (not separately retained; first occurrence used)")
        for split, qpath, bench_qids, goldset in [
            ("train",dpath/"qrels_train.txt",tr_q,tr_g),
            ("dev",dpath/"qrels_dev.txt",dv_q,dv_g)]:
            rows,bad=read_qrels(qpath)
            qidset=set(r[0] for r in rows); qdocset=set(r[2] for r in rows)
            pairs=[(r[0],r[2]) for r in rows]
            dup_pairs=[p for p,c in collections.Counter(pairs).items() if c>1]
            dup_qids=[q for q,c in collections.Counter(r[0] for r in rows).items() if c>1]
            missing_qids=sorted(qidset-bench_qids)
            missing_docs=sorted(qdocset-doc_ids)
            qrels_gold_coverage=len(qdocset & doc_ids)/len(qdocset) if qdocset else 1
            lines.append(f"[QRELS {split}] rows={len(rows)} malformed={len(bad)} unique_qids={len(qidset)} unique_docs={len(qdocset)} unique_pairs={len(set(pairs))}")
            lines.append(f"Duplicate QID-DOC pairs: {len(dup_pairs)} | sample: {dup_pairs[:10]}")
            lines.append(f"QIDs with multiple qrels: {len(dup_qids)}")
            lines.append(f"Qrels QIDs absent from benchmark turns: {len(missing_qids)} | sample: {missing_qids[:20]}")
            lines.append(f"Qrels doc IDs absent from documents: {len(missing_docs)} | sample: {missing_docs[:20]}")
            lines.append(f"Qrels document ID coverage: {qrels_gold_coverage:.4%}")
            # direct gold IDs are checked against docs; benchmark/qrels coverage are separate
            gold_missing=sorted(goldset-doc_ids)
            lines.append(f"Benchmark direct gold IDs collected: {len(goldset)} | absent from docs: {len(gold_missing)} | sample: {gold_missing[:20]}")
            # qrels and direct gold agreement, when direct annotations exist
            if goldset:
                qrels_overlap=len(goldset & qdocset)
                lines.append(f"Direct gold ID overlap with qrels doc set (set-level; not per query): {qrels_overlap}/{len(goldset)}")
    # cross-domain doc IDs duplicate check
    duplicates=[k for k,c in global_docs.items() if c>1]
    lines += ["", "="*90, "CROSS-DOMAIN DOCUMENT ID CHECK", f"IDs duplicated across domain files: {len(duplicates)}", f"Sample: {duplicates[:50]}"]
    lines += ["", "END OF AUDIT"]
    with open(OUT,"w",encoding="utf-8") as f: f.write("\n".join(lines))
    print("\n".join(lines[:30]))
    print(f"\nFull report saved to: {OUT}")

if __name__=="__main__": main()
