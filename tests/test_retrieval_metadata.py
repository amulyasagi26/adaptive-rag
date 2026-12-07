import numpy as np
import pytest
from src.chunking import Chunk
from src.evaluation import supporting_fact_recall


def test_legacy_sentence_metadata_preserves_whole_sentence_assumption():
    chunks = [Chunk("d:0", "d", "Page", "text", 2, (0, 2), ("q",))]
    assert supporting_fact_recall(chunks, [("Page", 0), ("Page", 2)]) == 1.0
    assert np.isclose(supporting_fact_recall(chunks, [("Page", 1)]), 0.0)


def fragment(start, end, *, document_id="d", index=0, total=10):
    return Chunk(
        f"{document_id}:{index}:{start}", document_id, "Page", "fragment", end - start,
        (index,), ("q",), ((index, start, end, total),),
    )


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        ([(0, 4)], 0.0),  # Missing the suffix.
        ([(4, 10)], 0.0),  # Missing the prefix.
        ([(0, 10)], 1.0),
        ([(4, 10), (0, 4)], 1.0),  # Retrieval order is irrelevant.
        ([(0, 4), (0, 4), (0, 4)], 0.0),  # Repeated tokens do not fill a gap.
        ([(0, 6), (4, 10)], 1.0),  # Overlapping spans cover the sentence.
        ([(0, 8), (2, 4), (8, 10)], 1.0),  # Nested spans do not shorten coverage.
        ([(0, 4), (5, 10)], 0.0),  # An interior gap prevents full coverage.
        ([(0, 4), (4, 10), (4, 10)], 1.0),  # Duplicate complete retrieval is safe.
    ],
)
def test_supporting_fact_recall_requires_union_of_all_sentence_tokens(spans, expected):
    chunks = [fragment(start, end) for start, end in spans]
    assert supporting_fact_recall(chunks, [("Page", 0)]) == expected


def test_fragments_from_different_document_variants_do_not_complete_a_sentence():
    chunks = [fragment(0, 4, document_id="variant-a"), fragment(4, 10, document_id="variant-b")]
    assert supporting_fact_recall(chunks, [("Page", 0)]) == 0.0

    chunks.append(fragment(4, 10, document_id="variant-a"))
    assert supporting_fact_recall(chunks, [("Page", 0)]) == 1.0


def test_sentence_indices_and_lengths_are_evaluated_independently():
    chunks = [fragment(0, 4, index=0), fragment(4, 10, index=1), fragment(0, 10, index=2)]
    assert supporting_fact_recall(chunks, [("Page", 0), ("Page", 1), ("Page", 2)]) == pytest.approx(1 / 3)
    assert supporting_fact_recall([fragment(0, 4, total=10), fragment(4, 8, total=8)], [("Page", 0)]) == 0.0


def test_explicit_empty_spans_do_not_fall_back_to_legacy_sentence_indices():
    chunk = Chunk("d:0", "d", "Page", "text", 2, (0,), ("q",), ())
    assert supporting_fact_recall([chunk], [("Page", 0)]) == 0.0
