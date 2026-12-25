"""
BM25 for RETECO Track 2, any domain and split.

Replaces the per-domain scripts built on BM25Okapi. The scoring follows the
organizers' published setup (Lucene English analyzer, k1=0.9, b=0.4, top 1000):

- text goes through lowercase, English stopword removal and Porter stemming;
- the query is weighted with BM25 too, so a term repeated many times in the
  conversation history does not dominate the score.

Examples (run from the repository root):
    python src/retrieval/bm25_lucene.py --domain biology --split dev
    python src/retrieval/bm25_lucene.py --domain all --split dev
    python src/retrieval/bm25_lucene.py --domain biology --split dev \
        --parquet hdfs://localhost:9000/IE212/dataset/processed/track2
"""

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import Stemmer
from scipy.sparse import csc_matrix

from retrieval_metrics import METRICS, evaluate

DOMAINS = [
    "biology", "drones", "earth_science", "economics", "hardware", "law",
    "medicalsciences", "politics", "psychology", "robotics",
    "sustainable_living",
]

K1 = 0.9
B = 0.4
TOP_K = 1000
NO_HISTORY = "no previous conversation."

# Lucene's EnglishAnalyzer stopword set
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)

# Approximates Lucene's StandardTokenizer: a dot or apostrophe between two
# letters, and a dot, comma or apostrophe between two digits, stay in the token
TOKEN = re.compile(
    r"\w+(?:(?:(?<=[^\W\d_])[.'’](?=[^\W\d_])|(?<=\d)[.,'’](?=\d))\w+)*"
)
POSSESSIVE = re.compile(r"['’]s$")

_stemmer = Stemmer.Stemmer("porter")


def tokenize(text):
    tokens = (POSSESSIVE.sub("", t) for t in TOKEN.findall(text.lower()))
    # Like Lucene, leave words of one or two letters ("us") unstemmed
    return [
        _stemmer.stemWord(t) if len(t) > 2 else t
        for t in tokens if t and t not in STOPWORDS
    ]


class BM25:
    def __init__(self, texts, k1=K1, b=B):
        self.k1, self.b = k1, b
        self.vocab = {}
        rows, cols, tfs, lengths = [], [], [], []
        for row, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for token, tf in counts.items():
                rows.append(row)
                cols.append(self.vocab.setdefault(token, len(self.vocab)))
                tfs.append(tf)

        n = len(lengths)
        if not self.vocab:
            raise ValueError("The corpus has no indexable text.")
        rows, cols = np.array(rows), np.array(cols)
        tfs = np.array(tfs, dtype=np.float64)
        lengths = np.array(lengths, dtype=np.float64)
        self.avgdl = lengths.mean()

        df = np.bincount(cols, minlength=len(self.vocab))
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        weights = self.idf[cols] * self._saturate(tfs, lengths[rows])
        self.matrix = csc_matrix(
            (weights, (rows, cols)), shape=(n, len(self.vocab))
        )

    def _saturate(self, tf, length):
        norm = 1 - self.b + self.b * length / self.avgdl
        return tf / (tf + self.k1 * norm)

    def scores(self, query):
        counts = Counter(t for t in tokenize(query) if t in self.vocab)
        if not counts:
            return np.zeros(self.matrix.shape[0])
        terms = np.array([self.vocab[t] for t in counts])
        tf = np.array(list(counts.values()), dtype=np.float64)
        weights = self.idf[terms] * self._saturate(tf, tf.sum())
        return self.matrix[:, terms] @ weights

    def search(self, query, top_k=TOP_K):
        """Return (document index, score) pairs, best first, score > 0."""
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def load_jsonl_corpus(data_dir, domain):
    ids, texts = [], []
    path = Path(data_dir) / "track2_recor" / domain / "documents.jsonl"
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                doc = json.loads(line)
                ids.append(str(doc["doc_id"]))
                texts.append(doc["content"] or "")
    return ids, texts


def load_parquet_corpus(path, domain):
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[*]")
        .appName(f"IE212_BM25_{domain}").getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    rows = (
        spark.read.parquet(path).filter(f"domain = '{domain}'")
        .select("doc_id", "content").collect()
    )
    return [str(r["doc_id"]) for r in rows], [r["content"] or "" for r in rows]


def load_queries(data_dir, domain, split, mode):
    """mode is 'turn' (current question only) or 'history'."""
    path = Path(data_dir) / "track2_recor" / domain / f"benchmark_{split}.json"
    with open(path, encoding="utf-8") as file:
        conversations = json.load(file)

    queries = {}
    for conversation in conversations:
        for turn in conversation["turns"]:
            text = turn["query"].strip()
            history = (turn.get("conversation_history") or "").strip()
            if mode == "history" and history.lower() not in ("", NO_HISTORY):
                text = f"{history}\n{text}"
            queries[f"{conversation['id']}_turn_{turn['turn_id']}"] = text
    return queries


def load_qrels(data_dir, domain, split):
    qrels = {}
    path = Path(data_dir) / "track2_recor" / domain / f"qrels_{split}.txt"
    with open(path, encoding="utf-8") as file:
        for line in file:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 4:
                parts = line.split()
            if len(parts) == 4:
                query_id, _, doc_id, relevance = parts
                qrels.setdefault(query_id, {})[doc_id] = int(relevance)
    return qrels


def write_run(run, path, name):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for query_id, ranking in run.items():
            for rank, (doc_id, score) in enumerate(ranking, start=1):
                file.write(
                    f"{query_id} Q0 {doc_id} {rank} {score:.8f} {name}\n"
                )


def write_summary(rows, path):
    """Save one row per domain and mode, plus the average over domains."""
    fields = ["mode", "domain", "documents", "queries", *METRICS,
              "index_seconds", "query_ms"]
    out = list(rows)
    for mode in dict.fromkeys(r["mode"] for r in rows):
        group = [r for r in rows if r["mode"] == mode]
        if len(group) > 1:
            out.append({
                "mode": mode, "domain": f"MACRO ({len(group)} domains)",
                "documents": sum(r["documents"] for r in group),
                "queries": sum(r["queries"] for r in group),
                **{m: float(np.mean([r[m] for r in group]))
                   for m in (*METRICS, "index_seconds", "query_ms")},
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in out:
            writer.writerow({
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in row.items()
            })
    return out


def run_domain(domain, args):
    if args.parquet:
        doc_ids, texts = load_parquet_corpus(args.parquet, domain)
    else:
        doc_ids, texts = load_jsonl_corpus(args.data, domain)

    start = time.perf_counter()
    index = BM25(texts)
    index_seconds = time.perf_counter() - start
    qrels = load_qrels(args.data, domain, args.split)

    rows = []
    for mode in args.modes:
        queries = load_queries(args.data, domain, args.split, mode)
        start = time.perf_counter()
        run = {
            query_id: [(doc_ids[i], s) for i, s in index.search(text)]
            for query_id, text in queries.items()
        }
        query_ms = 1000 * (time.perf_counter() - start) / len(queries)
        name = f"bm25_lucene_{mode}"
        write_run(run, args.out / f"{name}_{domain}_{args.split}.run", name)
        metrics = evaluate(qrels, run)
        rows.append({
            "mode": mode, "domain": domain, "documents": len(doc_ids),
            "queries": len(queries), **metrics,
            "index_seconds": index_seconds, "query_ms": query_ms,
        })
        print(f"{domain:20s} {mode:8s} " + "  ".join(
            f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--domain", nargs="+", default=["all"],
                        choices=[*DOMAINS, "all"])
    parser.add_argument("--split", default="dev", choices=["train", "dev"])
    parser.add_argument("--modes", nargs="+", default=["turn", "history"],
                        choices=["turn", "history"])
    parser.add_argument("--data", type=Path, default=Path("reteco_data"))
    parser.add_argument("--parquet",
                        help="read the corpus from this HDFS or local Parquet")
    parser.add_argument("--out", type=Path, default=Path("results/bm25_lucene"))
    args = parser.parse_args()

    domains = DOMAINS if "all" in args.domain else args.domain
    rows = [row for domain in domains for row in run_domain(domain, args)]
    label = "all" if len(domains) == len(DOMAINS) else "_".join(domains)
    path = args.out / f"summary_{label}_{args.split}.csv"
    for row in write_summary(rows, path):
        if row["domain"].startswith("MACRO"):
            print(f"{row['domain']} {row['mode']}: nDCG@10={row['ndcg@10']:.4f}")
    print("Saved", path)


if __name__ == "__main__":
    main()
