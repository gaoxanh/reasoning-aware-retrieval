import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "retrieval"
sys.path.insert(0, str(SRC))

from bm25_lucene import BM25, load_queries, tokenize  # noqa: E402
from retrieval_metrics import evaluate  # noqa: E402

DOCS = {
    "a.txt": "Cats are sleeping on the warm sofa",
    "b.txt": "The dog barks at a sleeping cat",
    "c.txt": "Volcanic eruptions release sulfur gases",
}


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The cats are sleeping") == ["cat", "sleep"]
    assert tokenize("the bird's wing, 3.14") == ["bird", "wing", "3.14"]


def test_search_matches_inflected_words_and_skips_misses():
    index = BM25(list(DOCS.values()))
    assert [i for i, _ in index.search("eruption of a volcano's gas")] == [2]
    assert index.search("quantum") == []


def test_metrics_count_missing_queries_as_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    scores = evaluate(qrels, {"q1": [("x", 2.0), ("a", 1.0)]})
    assert scores["mrr"] == 0.25
    assert scores["recall@10"] == 0.5
    assert scores["ndcg@10"] == pytest.approx(0.6309 / 2, abs=1e-4)


def test_command_line_end_to_end(tmp_path):
    folder = tmp_path / "data" / "track2_recor" / "biology"
    folder.mkdir(parents=True)
    (folder / "documents.jsonl").write_text("\n".join(
        json.dumps({"doc_id": d, "content": c}) for d, c in DOCS.items()))
    (folder / "benchmark_dev.json").write_text(json.dumps([{
        "id": 7, "turns": [
            {"turn_id": 1, "query": "What do volcanic eruptions release?",
             "conversation_history": "No previous conversation."},
            {"turn_id": 2, "query": "Is it harmful?",
             "conversation_history": "Q: volcanic eruptions\nA: sulfur"},
        ]}]))
    (folder / "qrels_dev.txt").write_text(
        "7_turn_1\t0\tc.txt\t1\n7_turn_2\t0\tc.txt\t1\n")

    data = tmp_path / "data"
    assert load_queries(data, "biology", "dev", "turn")["7_turn_2"] == \
        "Is it harmful?"
    subprocess.run(
        [sys.executable, SRC / "bm25_lucene.py", "--domain", "biology",
         "--data", data, "--out", tmp_path / "out"], check=True)
    summary = (tmp_path / "out" / "summary_biology_dev.csv").read_text()
    assert "turn,biology,3,2,0.5000" in summary
    assert "history,biology,3,2,1.0000" in summary
