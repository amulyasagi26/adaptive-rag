"""Exercise real FAISS without model or dataset downloads."""

import json

import numpy as np
import pytest

from src.chunking import Chunk
from src.evaluation import supporting_fact_recall
from src.retrieval import FaissRetriever

faiss = pytest.importorskip("faiss")


def test_saved_index_and_sentence_spans_preserve_retrieval_metrics(tmp_path):
    chunks = [
        Chunk("d:0", "d", "Page", "first half", 2, (0,), ("q",), ((0, 0, 2, 4),)),
        Chunk("d:1", "d", "Page", "second half", 2, (0,), ("q",), ((0, 2, 4, 4),)),
    ]
    retriever = FaissRetriever.build(chunks, np.eye(2, dtype="float32"))
    retriever.save(tmp_path)

    stored = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    restored = FaissRetriever(faiss.read_index(str(tmp_path / "index.faiss")),
                              [Chunk(**record) for record in stored])
    vector = np.array([1.0, 0.0], dtype="float32")
    first = restored.search_vector(vector, top_k=1)
    assert first[0]["score"] == pytest.approx(1.0)
    assert first[0]["chunk"].chunk_id == "d:0"
    assert supporting_fact_recall([item["chunk"] for item in first], [("Page", 0)]) == 0.0

    both = restored.search_vector(vector, top_k=5)
    assert len(both) == 2
    assert supporting_fact_recall([item["chunk"] for item in both], [("Page", 0)]) == 1.0
