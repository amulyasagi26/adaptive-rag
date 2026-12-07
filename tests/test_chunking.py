from src.chunking import WhitespaceTokenizer, chunk_document
from src.data import Document
from src.evaluation import supporting_fact_recall


def test_chunks_respect_token_limit_and_metadata():
    document = Document("doc-1", "Example", ["one two three", "four five six", "seven"], ("q1",))
    chunks = chunk_document(document, WhitespaceTokenizer(), chunk_size=4)
    assert [chunk.token_count for chunk in chunks] == [3, 4]
    assert chunks[0].source_sentence_indices == (0,)
    assert chunks[1].source_sentence_indices == (1, 2)
    assert chunks[0].source_sentence_spans == ((0, 0, 3, 3),)
    assert chunks[1].source_sentence_spans == ((1, 0, 3, 3), (2, 0, 1, 1))
    assert all(chunk.document_id == "doc-1" for chunk in chunks)


def test_long_sentence_fragments_preserve_offsets_and_require_complete_retrieval():
    document = Document("doc-1", "Example", ["one two three four five six seven"], ("q1",))
    chunks = chunk_document(document, WhitespaceTokenizer(), chunk_size=3)

    assert [chunk.source_sentence_spans for chunk in chunks] == [
        ((0, 0, 3, 7),), ((0, 3, 6, 7),), ((0, 6, 7, 7),),
    ]
    assert [chunk.token_count for chunk in chunks] == [3, 3, 1]
    assert supporting_fact_recall(chunks[:2], [("Example", 0)]) == 0.0
    assert supporting_fact_recall(chunks, [("Example", 0)]) == 1.0
