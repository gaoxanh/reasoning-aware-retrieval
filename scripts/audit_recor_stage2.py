from pathlib import Path
import json, re, collections

ROOT = Path(r'D:\IE212\IE212-RAG\reteco_data\track2_recor')
OUT = ROOT.parent / 'RETECO_stage2_schema_audit.txt'
DOMAINS = ['biology','drones','earth_science','economics','hardware','law','medicalsciences','politics','psychology','robotics','sustainable_living']

def describe(x, depth=0):
    if isinstance(x, dict):
        return {k: describe(v, depth+1) for k,v in list(x.items())[:12]}
    if isinstance(x, list):
        return {'list_len_sample':len(x), 'first_item':describe(x[0],depth+1) if x else None}
    if isinstance(x, str):
        return x[:180] + ('...' if len(x)>180 else '')
    return x

lines=[]
lines.append('RETECO Track2 RECOR — Stage 2 Schema/Integrity Reconnaissance')
lines.append(f'Root: {ROOT}')
lines.append('READ-ONLY: This script does not edit source files.')
lines.append('')
for dom in DOMAINS:
    folder=ROOT/dom
    lines.append('='*90); lines.append('DOMAIN: '+dom)
    for fname in ['benchmark_train.json','benchmark_dev.json','documents.jsonl','qrels_train.txt','qrels_dev.txt']:
        p=folder/fname
        lines.append(f'--- {fname} | exists={p.exists()} | bytes={p.stat().st_size if p.exists() else 0}')
        if not p.exists(): continue
        if fname.endswith('.json'):
            try:
                data=json.loads(p.read_text(encoding='utf-8'))
                lines.append(f'ROOT TYPE: {type(data).__name__}; length: {len(data) if hasattr(data,"__len__") else "n/a"}')
                sample=data[:2] if isinstance(data,list) else data
                lines.append('SAMPLE STRUCTURE: '+json.dumps(describe(sample),ensure_ascii=False)[:5000])
            except Exception as e: lines.append('JSON ERROR: '+repr(e))
        elif fname.endswith('.jsonl'):
            valid=0; malformed=[]; samples=[]; keys=collections.Counter()
            with p.open('r',encoding='utf-8') as f:
                for i,line in enumerate(f,1):
                    try:
                        obj=json.loads(line); valid+=1
                        if len(samples)<2: samples.append(obj)
                        if isinstance(obj,dict): keys.update(obj.keys())
                    except Exception as e:
                        if len(malformed)<15: malformed.append((i,repr(e),line[:240]))
            lines.append(f'VALID PARSED LINES: {valid}; malformed (sample capped 15): {len(malformed)}')
            lines.append('TOP-LEVEL KEYS: '+str(keys))
            for j,s in enumerate(samples,1): lines.append(f'SAMPLE {j}: '+json.dumps(describe(s),ensure_ascii=False)[:2500])
            if malformed:
                lines.append('MALFORMED SAMPLE:')
                for x in malformed: lines.append(f'  line {x[0]} | {x[1]} | {x[2]}')
        else:
            with p.open('r',encoding='utf-8') as f:
                sample=[line.rstrip('\n') for _,line in zip(range(8),f)]
            lines.append('FIRST 8 LINES:')
            lines.extend('  '+x for x in sample)
lines.append('\nEND OF RECONNAISSANCE REPORT')
OUT.write_text('\n'.join(lines),encoding='utf-8')
print('Done. Report saved to:', OUT)
print('Please upload the report:', OUT.name)
