import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import run_adaptive_experiment as experiment
from src.chunking import Chunk
from src.data import HotpotExample


@pytest.mark.parametrize("artifact", ["retrieval_results.csv", "indexes/fixed_256/index.faiss"])
def test_existing_artifacts_are_not_overwritten(tmp_path, monkeypatch, capsys, artifact):
    output_dir = tmp_path / "output"
    existing = output_dir / artifact
    existing.parent.mkdir(parents=True)
    existing.write_text("original", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["experiment", "--output-dir", str(output_dir)])
    monkeypatch.setattr(experiment, "load_hotpotqa", lambda **kwargs: pytest.fail("loaded dataset"))

    with pytest.raises(SystemExit) as error:
        experiment.main()

    assert error.value.code == 2
    assert "fresh --output-dir" in capsys.readouterr().err
    assert existing.read_text(encoding="utf-8") == "original"
    assert sorted(p for p in output_dir.rglob("*") if p.is_file()) == [existing]


def test_runner_evaluates_both_routers_and_preserves_generation(tmp_path, monkeypatch):
    examples = [
        HotpotExample("q1", "first question", "answer", [], [("Page", 0)]),
        HotpotExample("q2", "second question", "answer", [], [("Page", 0)]),
    ]
    calls = []
    generated_contexts = []

    class FakeEmbedder:
        tokenizer = object()

        def __init__(self, device):
            pass

        def embed_query(self, query):
            return np.array([1.0], dtype="float32")

    class FakeRetriever:
        def __init__(self, size):
            self.size = size
            self.chunks = [Chunk(str(size), "d", "Page", str(size),
                                 1000 if size == 512 else 10, (0,), ())]

        def search_vector(self, vector, top_k=5):
            calls.append((self.size, top_k))
            score = 0.9 if self.size == 512 else 0.8
            return [{"score": score, "chunk": self.chunks[0]}]

        def search(self, query, embedder, top_k=5):
            return self.search_vector(embedder.embed_query(query), top_k)

    class FakeGenerator:
        def __init__(self, device):
            pass

        def generate_answer(self, question, results):
            generated_contexts.append(results[0]["chunk"].text)
            return "answer"

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(experiment, "load_hotpotqa", lambda **kwargs: (examples, []))
    monkeypatch.setattr(experiment, "BGEEmbedder", FakeEmbedder)
    monkeypatch.setattr(experiment, "chunk_documents", lambda documents, tokenizer, chunk_size: chunk_size)
    monkeypatch.setattr(experiment, "semantic_chunk_documents", lambda *args: "semantic")
    monkeypatch.setattr(experiment, "build_retriever", lambda chunks, *args: FakeRetriever(chunks))
    monkeypatch.setattr(experiment, "QwenGenerator", FakeGenerator)
    output_dir = tmp_path / "fresh"
    monkeypatch.setattr(sys, "argv", ["experiment", "--output-dir", str(output_dir),
                                    "--top-k", "3", "--generation"])

    experiment.main()

    rows = json.loads((output_dir / "retrieval_results.json").read_text(encoding="utf-8"))
    csv_rows = pd.read_csv(output_dir / "retrieval_results.csv")
    summary = pd.read_csv(output_dir / "retrieval_summary.csv")
    assert len(rows) == len(csv_rows) == 12
    for question in examples:
        by_method = [row for row in rows if row["question_id"] == question.question_id]
        assert [row["method"] for row in by_method] == [
            "fixed", "fixed", "fixed", "adaptive", "adaptive_similarity_only", "semantic"
        ]
        assert [row["chunk_size"] for row in by_method] == [256, 512, 1024, 256, 512, None]
        assert all(row["supporting_fact_recall"] == 1.0 for row in by_method)
        assert [row["retrieved_tokens"] for row in by_method] == [10, 1000, 10, 10, 1000, 10]
        assert all(row["retrieval_latency_ms"] >= 0 for row in by_method)
    assert set(summary["method"]) == {"fixed", "adaptive", "adaptive_similarity_only", "semantic"}
    assert set(csv_rows["method"]) == set(summary["method"])
    assert all(top_k == 3 for _, top_k in calls)
    assert len(calls) == 20
    assert generated_contexts == ["256", "256"]
    assert len(pd.read_csv(output_dir / "generation_results.csv")) == 2
