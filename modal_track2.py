"""
Run RETECO Track 2 retrieval on Modal, with the data kept in a Modal Volume.

Setup, once:
    pip install modal
    modal setup

Then, from the repository root:
    modal run modal_track2.py --step data
    modal run modal_track2.py --step bm25  --domain all --split dev
    modal run modal_track2.py --step dense --domain biology --split dev
    modal run modal_track2.py --step dense --domain all --split dev

Run files and score tables are copied to results/modal/. Corpus embeddings are
cached in the Volume, so a second split or a rerun only encodes the queries.
"""

import subprocess
import sys
from pathlib import Path

import modal

VOLUME_PATH = "/vol"
DATA = f"{VOLUME_PATH}/reteco_data"
OUT = f"{VOLUME_PATH}/results"
MODEL = "Qwen/Qwen3-Embedding-0.6B"
TASK = (
    "Instruct: Given a conversation, retrieve passages that answer the "
    "user's last question\nQuery: "
)
MAX_TOKENS = 1024
MINUTES = 60

app = modal.App("reteco-track2")
volume = modal.Volume.from_name("reteco-track2", create_if_missing=True)

base = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy", "scipy", "PyStemmer", "huggingface_hub"
)
gpu_image = base.pip_install("torch", "transformers", "sentence-transformers")


def with_code(image):
    return image.env({
        "HF_HOME": f"{VOLUME_PATH}/hf", "PYTHONPATH": "/root/retrieval",
    }).add_local_dir("src/retrieval", "/root/retrieval")


@app.function(image=with_code(base), volumes={VOLUME_PATH: volume},
              timeout=60 * MINUTES)
def download():
    from huggingface_hub import snapshot_download

    snapshot_download(
        "DataScience-UIBK/RETECO-SemEval2027", repo_type="dataset",
        allow_patterns=["track2_recor/*"], local_dir=DATA,
    )
    volume.commit()
    return sorted(p.name for p in Path(DATA, "track2_recor").iterdir())


@app.function(image=with_code(base), volumes={VOLUME_PATH: volume},
              cpu=2, memory=8192, timeout=60 * MINUTES)
def bm25(domain, split):
    out = f"{OUT}/bm25_lucene"
    subprocess.run(
        [sys.executable, "/root/retrieval/bm25_lucene.py", "--domain", domain,
         "--split", split, "--data", DATA, "--out", out],
        check=True,
    )
    volume.commit()
    names = [f"bm25_lucene_{m}_{domain}_{split}.run" for m in ("turn", "history")]
    names.append(f"summary_{domain}_{split}.csv")
    return {name: Path(out, name).read_bytes() for name in names}


@app.function(image=with_code(gpu_image), volumes={VOLUME_PATH: volume},
              gpu="A10G", memory=16384, timeout=180 * MINUTES, max_containers=4)
def dense(domain, split):
    import time

    import numpy as np
    import torch
    from bm25_lucene import (
        load_jsonl_corpus, load_qrels, load_queries, write_run, write_summary,
    )
    from retrieval_metrics import evaluate
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        MODEL, device="cuda", model_kwargs={"torch_dtype": torch.float16},
        tokenizer_kwargs={"padding_side": "left"},
    )
    # Keep the newest part of a long conversation, not the oldest
    model.tokenizer.truncation_side = "left"
    model.max_seq_length = MAX_TOKENS

    doc_ids, texts = load_jsonl_corpus(DATA, domain)
    cache = Path(VOLUME_PATH, "embeddings", MODEL.replace("/", "__"),
                 f"{domain}.npz")
    index_seconds = 0.0
    embeddings = None
    if cache.exists():
        with np.load(cache) as saved:
            if saved["ids"].tolist() == doc_ids:
                embeddings = saved["embeddings"]
    if embeddings is None:
        # Passages lead with their topic, so cut long ones at the end
        model.tokenizer.truncation_side = "right"
        start = time.perf_counter()
        embeddings = model.encode(
            texts, batch_size=64, normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float16)
        index_seconds = time.perf_counter() - start
        model.tokenizer.truncation_side = "left"
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ids=np.array(doc_ids), embeddings=embeddings)
        volume.commit()

    corpus = torch.from_numpy(embeddings).cuda().float()
    qrels = load_qrels(DATA, domain, split)
    out = Path(OUT, "dense")
    rows, names = [], []
    for mode in ("turn", "history"):
        queries = load_queries(DATA, domain, split, mode)
        start = time.perf_counter()
        vectors = model.encode(
            [TASK + text for text in queries.values()], batch_size=16,
            normalize_embeddings=True, convert_to_tensor=True,
        ).float()
        top = torch.topk(vectors @ corpus.T, min(1000, len(doc_ids)))
        scores, indices = top.values.tolist(), top.indices.tolist()
        query_ms = 1000 * (time.perf_counter() - start) / len(queries)
        run = {
            query_id: [(doc_ids[i], s) for i, s in zip(idx, sc)]
            for query_id, idx, sc in zip(queries, indices, scores)
        }
        name = f"dense_{mode}_{domain}_{split}.run"
        write_run(run, out / name, f"dense_{mode}")
        names.append(name)
        rows.append({
            "mode": mode, "domain": domain, "documents": len(doc_ids),
            "queries": len(queries), **evaluate(qrels, run),
            "index_seconds": index_seconds, "query_ms": query_ms,
        })
    summary = f"summary_{domain}_{split}.csv"
    write_summary(rows, out / summary)
    volume.commit()
    return {name: (out / name).read_bytes() for name in [*names, summary]}


def merge_summaries(folder, domains, split):
    """Combine the per-domain tables into one, with the average over domains."""
    import csv

    lines, totals = [], {}
    for domain in domains:
        path = folder / f"summary_{domain}_{split}.csv"
        with open(path, encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                lines.append(row)
                totals.setdefault(row["mode"], []).append(float(row["ndcg@10"]))
    path = folder / f"summary_all_{split}.csv"
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    for mode, values in totals.items():
        print(f"{folder.name} {mode}: nDCG@10 = {sum(values) / len(values):.4f}"
              f" (average of {len(values)} domains)")
    print("Saved", path)


@app.local_entrypoint()
def main(step: str = "bm25", domain: str = "all", split: str = "dev"):
    domains = [
        "biology", "drones", "earth_science", "economics", "hardware", "law",
        "medicalsciences", "politics", "psychology", "robotics",
        "sustainable_living",
    ]
    if step == "data":
        print("Domains in the Volume:", ", ".join(download.remote()))
        return
    if step not in ("bm25", "dense"):
        raise SystemExit("--step must be data, bm25 or dense")
    if split not in ("train", "dev"):
        raise SystemExit("--split must be train or dev")
    if domain != "all":
        if domain not in domains:
            raise SystemExit(f"Unknown domain: {domain}")
        domains = [domain]

    folder = Path("results/modal") / step
    folder.mkdir(parents=True, exist_ok=True)
    function = bm25 if step == "bm25" else dense
    for files in function.map(domains, kwargs={"split": split}):
        for name, content in files.items():
            (folder / name).write_bytes(content)
    merge_summaries(folder, domains, split)
