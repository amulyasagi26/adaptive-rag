"""Small retrieval and answer-quality evaluation helpers."""

import re
import string
from collections import defaultdict

from .chunking import Chunk


def supporting_fact_recall(retrieved_chunks: list[Chunk], supporting_facts: list[tuple[str, int]]) -> float:
    """Return the fraction of supporting sentences fully covered by retrieval.

    Fragments must jointly cover every token of a sentence from one document;
    fragments from different document variants cannot complete one another.
    Legacy chunks without span metadata retain the whole-sentence assumption.
    """
    target = set(supporting_facts)
    if not target:
        return 0.0
    found: set[tuple[str, int]] = set()
    sentence_spans: dict[tuple[str, str, int, int], list[tuple[int, int]]] = defaultdict(list)
    for chunk in retrieved_chunks:
        if chunk.source_sentence_spans is None:
            found.update((chunk.title, index) for index in chunk.source_sentence_indices)
            continue
        for index, start, end, total in chunk.source_sentence_spans:
            if 0 <= start < end <= total:
                sentence_spans[(chunk.document_id, chunk.title, index, total)].append((start, end))

    for (_, title, index, total), spans in sentence_spans.items():
        covered_until = 0
        for start, end in sorted(spans):
            if start > covered_until:
                break
            covered_until = max(covered_until, end)
        if covered_until == total:
            found.add((title, index))
    return len(target & found) / len(target)


def retrieved_token_count(retrieved_chunks: list[Chunk]) -> int:
    """Count the tokenizer tokens carried by a retrieved context."""
    return sum(chunk.token_count for chunk in retrieved_chunks)


def normalize_answer(answer: str) -> str:
    """Normalize an answer for simple exact-match and token-F1 scoring."""
    answer = answer.lower()
    answer = answer.translate(str.maketrans("", "", string.punctuation))
    answer = re.sub(r"\b(a|an|the)\b", " ", answer)
    return " ".join(answer.split())


def answer_exact_match(prediction: str, reference: str) -> float:
    """Return 1 when normalized prediction and reference are identical."""
    return float(normalize_answer(prediction) == normalize_answer(reference))


def answer_token_f1(prediction: str, reference: str) -> float:
    """Return token-level F1 after standard answer normalization."""
    predicted_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)

    overlap = sum((min(predicted_tokens.count(token), reference_tokens.count(token)) for token in set(predicted_tokens)))
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)
