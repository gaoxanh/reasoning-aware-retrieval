#!/usr/bin/env python3
"""
Read-only integrity inspection for RETECO Track 2 RECOR.
Does NOT alter source files. Run:
  python inspect_recor.py "D:\IE212\IE212-RAG\RETECO_DATA\track2_recor"
or simply:
  python inspect_recor.py
and enter the folder when prompted.
"""
import sys, os, json, re, csv, collections
from pathlib import Path

DOMAINS = ["biology","drones","earth_science","economics","hardware","law",
           "medicalsciences","politics","psychology","robotics","sustainable_living"]
FILES = ["benchmark_train.json","benchmark_dev.json","documents.jsonl","qrels_train.txt","qrels_dev.txt"]

def read_json(path):
    raw = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(raw), None
    except Exception as e:
        return None, str(e)

def get_records(path):
    data, err = read_json(path)
    if err:
        # JSONL fallback
        records, bad = [], []
        for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip(): continue
            try: records.append(json.loads(line))
            except Exception as e: bad.append((i, str(e)))
        return records, ("jsonl", bad) if records or bad else ("json", err)
    if isinstance(data, list): return data, ("json", [])
    if isinstance(data, dict):
        # common wrappers, otherwise report the dict as one record
        for key in ("data","records","examples","queries","documents","items"):
            if isinstance(data.get(key), list): return data[key], ("json", [])
        return [data], ("json", [])
    return [data], ("json", [])

def id_candidates(obj):
    if not isinstance(obj, dict): return []
    return [obj[k] for k in obj if k.lower() in ("id","doc_id","document_id","query_id","qid","conversation_id","example_id","gold_id")]

def scan_qrels(path):
    lines=path.read_text(encoding="utf-8-sig").splitlines()
    valid=[]; bad=[]; qids=set(); docids=set(); pairs=set()
    for n,line in enumerate(lines,1):
        if not line.strip() or line.lstrip().startswith("#"): continue
        parts=re.split(r"\s+",line.strip())
        if len(parts)<3: bad.append((n,line)); continue
        qid=parts[0]; docid=parts[2] if len(parts)>=4 else parts[1]
        qids.add(qid); docids.add(docid); pairs.add((qid,docid)); valid.append(parts)
    return len(valid), len(qids), len(docids), len(pairs), bad

def main():
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(input("Folder track2_recor: ").strip().strip('"'))
    if not root.exists():
        print("ERROR: Folder not found:",root); return
    out=[]
    out.append("RETECO RECOR READ-ONLY DATA INTEGRITY REPORT")
    out.append("Root: "+str(root.resolve()))
    out.append("="*80)
    overall={}
    for domain in DOMAINS:
        d=root/domain
        out.append(f"\n[{domain}]")
        if not d.exists():
            out.append("DOMAIN MISSING"); overall[domain]="MISSING"; continue
        for fname in FILES:
            p=d/fname
            if not p.exists(): out.append(f"  MISSING FILE: {fname}"); continue
            size=p.stat().st_size
            out.append(f"  {fname} | {size:,} bytes")
            if fname.endswith(".json") or fname.endswith(".jsonl"):
                records, meta=get_records(p)
                out.append(f"    records/items: {len(records)}; reader={meta[0] if meta else 'unknown'}")
                if meta and meta[0]=="jsonl" and meta[1]:
                    out.append(f"    malformed JSONL lines: {len(meta[1])}; first={meta[1][:3]}")
                if records:
                    first=records[0]
                    out.append("    first-record type: "+type(first).__name__)
                    if isinstance(first,dict):
                        out.append("    first-record keys: "+", ".join(sorted(map(str,first.keys()))))
                        sample={}
                        for k,v in first.items():
                            if isinstance(v,(str,int,float,bool)) or v is None: sample[k]=v
                            elif isinstance(v,list): sample[k]=f"<list len={len(v)} sample={v[:2]}>"
                            elif isinstance(v,dict): sample[k]=f"<dict keys={list(v.keys())[:10]}>"
                            else: sample[k]=f"<{type(v).__name__}>"
                        out.append("    first-record sample: "+json.dumps(sample,ensure_ascii=False)[:1500])
                    # ID duplicate scan, heuristic
                    idvals=[]
                    for r in records:
                        if isinstance(r,dict):
                            for k,v in r.items():
                                if k.lower() in ("id","doc_id","document_id","query_id","qid","conversation_id","example_id") and isinstance(v,(str,int)):
                                    idvals.append((k,str(v)))
                    if idvals:
                        c=collections.Counter(idvals)
                        dup=[x for x,n in c.items() if n>1]
                        out.append(f"    repeated (field,id) pairs within file: {len(dup)}")
            elif fname.endswith(".txt"):
                stats=scan_qrels(p)
                out.append(f"    qrels rows={stats[0]}, unique_qids={stats[1]}, unique_docids={stats[2]}, unique_pairs={stats[3]}, malformed={len(stats[4])}")
                if stats[4][:3]: out.append("    malformed samples: "+repr(stats[4][:3]))
        overall[domain]="OK"
    out.append("\n"+"="*80)
    out.append("Inspection completed. No source files were changed.")
    report="\n".join(out)
    print(report)
    report_path=root.parent/"RETECO_REC0R_integrity_report.txt"
    try:
        report_path.write_text(report,encoding="utf-8")
        print("\nReport saved to:",report_path)
    except Exception as e: print("Could not save report:",e)
if __name__=="__main__": main()
