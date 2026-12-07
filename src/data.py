"""HotpotQA loading and development-corpus preparation."""

from dataclasses import dataclass
from collections.abc import Collection
from typing import Any


@dataclass(frozen=True)
class HotpotExample:
    question_id: str
    question: str
    answer: str
    contexts: list[dict[str, Any]]
    supporting_facts: list[tuple[str, int]]


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    sentences: list[str]
    source_question_ids: tuple[str, ...]


def parse_hotpot_record(record: dict[str, Any]) -> HotpotExample:
    """Parse one record while keeping answers/labels out of document text."""
    raw_context = record["context"]

    if isinstance(raw_context, dict):
        context_pairs = zip(raw_context["title"], raw_context["sentences"])
    else:
        context_pairs = raw_context

    contexts = [{"title": title, "sentences": list(sentences)} for title, sentences in context_pairs]
    labels = record.get("supporting_facts", {})
    if isinstance(labels, dict) and "title" in labels and "sent_id" in labels:
        supporting = [(str(title), int(index)) for title, index in zip(labels["title"], labels["sent_id"])]
    elif isinstance(labels, dict):
        supporting = [(str(title), int(index)) for title, indices in labels.items() for index in indices]
    else:
        supporting = [(str(title), int(index)) for title, index in labels]
    return HotpotExample(
        question_id=str(record.get("_id", record.get("id", ""))),
        question=str(record["question"]), answer=str(record["answer"]),
        contexts=contexts, supporting_facts=supporting,
    )


def load_hotpotqa(
    sample_size: int = 50,
    seed: int = 14,
    split: str = "train",
    exclude_question_ids: Collection[str] = (),
) -> tuple[list[HotpotExample], list[Document]]:
    """Load an exact deterministic sample and its pooled context corpus.

    Exclusions allow calibration and evaluation to remain disjoint even when
    both use the training split. Oversized requests fail instead of silently
    changing the experiment size.
    """
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if split not in {"train", "validation"}:
        raise ValueError("split must be train or validation (test has no labels)")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install datasets to load HotpotQA: python -m pip install datasets") from exc
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    excluded = set(exclude_question_ids)
    examples = []
    for row in dataset.shuffle(seed=seed):
        example = parse_hotpot_record(row)
        if example.question_id not in excluded:
            examples.append(example)
        if len(examples) == sample_size:
            break
    if len(examples) != sample_size:
        raise ValueError(
            f"Requested {sample_size} examples but only {len(examples)} are available "
            f"in {split} after exclusions"
        )
    pooled: dict[str, dict[str, Any]] = {}
    for example in examples:
        for context in example.contexts:
            key = f"{context['title']}::{context['sentences']!r}"
            item = pooled.setdefault(key, {"title": context["title"], "sentences": context["sentences"], "questions": []})
            item["questions"].append(example.question_id)
    documents = [Document(str(i), item["title"], item["sentences"], tuple(sorted(set(item["questions"])))) for i, item in enumerate(pooled.values())]
    return examples, documents
