#!/usr/bin/env python
"""Compare fixed, semantic, and adaptive RAG on held-out HotpotQA questions.

Cost weights are selected on a separate training sample and corpus. Model
loading is expensive; retrieval artifacts are saved before optional generation.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import Chunk, chunk_documents
from src.data import load_hotpotqa
from src.embeddings import BGEEmbedder
from src.evaluation import answer_exact_match, answer_token_f1, retrieved_token_count, supporting_fact_recall
from src.generation import QwenGenerator, build_generation_prompt
from src.retrieval import FaissRetriever
from src.router import AdaptiveRouter
from src.semantic_chunking import SemanticChunkingConfig, semantic_chunk_documents


def build_retriever(chunks, embedder, output_dir: Path, name: str) -> FaissRetriever:
    print(f"Embedding {len(chunks)} chunks for {name}...", flush=True)
    retriever = FaissRetriever.build(chunks, embedder.embed_chunks(chunks))
    retriever.save(output_dir / name)
    return retriever


def retrieve_metrics(example, results, latency_ms, method, chunk_size=None, configuration=None):
    chunks = [item["chunk"] for item in results]
    return {
        "question_id": example.question_id, "question": example.question,
        "method": method,
        "configuration": configuration or (f"fixed_{chunk_size}" if method == "fixed" else method),
        "chunk_size": chunk_size,
        "supporting_fact_recall": supporting_fact_recall(chunks, example.supporting_facts),
        "retrieved_tokens": retrieved_token_count(chunks),
        "retrieval_latency_ms": latency_ms,
        "retrieved_titles": [chunk.title for chunk in chunks],
        "retrieved_chunk_ids": [chunk.chunk_id for chunk in chunks],
        "similarity_scores": [item["score"] for item in results],
    }


def select_cost_weight(rows):
    """Keep maximum calibration recall, then minimize tokens and finally weight."""
    summary = pd.DataFrame(rows).groupby("cost_weight", as_index=False).agg(
        questions_evaluated=("question_id", "count"),
        mean_supporting_fact_recall=("supporting_fact_recall", "mean"),
        mean_retrieved_tokens=("retrieved_tokens", "mean"))
    best_recall = summary["mean_supporting_fact_recall"].max()
    eligible = summary[summary["mean_supporting_fact_recall"].apply(
        lambda value: math.isclose(value, best_recall, rel_tol=0.0, abs_tol=1e-12))]
    selected = eligible.sort_values(["mean_retrieved_tokens", "cost_weight"]).iloc[0]
    return float(selected["cost_weight"]), summary


def calibrate(examples, retrievers, embedder, top_k, weights):
    """Sweep with one embedding and one search per question and index."""
    rows = []
    for example in examples:
        vector = embedder.embed_query(example.question)
        results_by_size = {size: retriever.search_vector(vector, top_k)
                           for size, retriever in sorted(retrievers.items())}
        for weight in weights:
            def objective(size):
                results = results_by_size[size]
                score = float(results[0]["score"]) if results else float("-inf")
                tokens = retrieved_token_count([item["chunk"] for item in results])
                return score - weight * tokens, -size
            size = max(results_by_size, key=objective)
            rows.append({**retrieve_metrics(example, results_by_size[size], None, "adaptive", size),
                         "cost_weight": weight})
    selected, summary = select_cost_weight(rows)
    return selected, rows, summary


def retrieval_summary(rows):
    # Routers retain selected sizes in detail, but all cohorts contribute to
    # one overall router result. Distinct fixed sizes remain separate.
    return pd.DataFrame(rows).groupby(["method", "configuration"], as_index=False).agg(
        questions_evaluated=("question_id", "count"),
        mean_supporting_fact_recall=("supporting_fact_recall", "mean"),
        mean_retrieved_tokens=("retrieved_tokens", "mean"),
        mean_retrieval_latency_ms=("retrieval_latency_ms", "mean"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def save_retrieval(output_dir, rows):
    write_json(output_dir / "retrieval_results.json", rows)
    pd.DataFrame(rows).to_csv(output_dir / "retrieval_results.csv", index=False)
    retrieval_summary(rows).to_csv(output_dir / "retrieval_summary.csv", index=False)


def save_generation(output_dir, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "generation_results.csv", index=False)
    summary = frame.groupby(["method", "configuration"], as_index=False).agg(
        questions_evaluated=("question_id", "count"),
        mean_answer_exact_match=("answer_exact_match", "mean"),
        mean_answer_token_f1=("answer_token_f1", "mean"),
        mean_prompt_tokens=("prompt_tokens", "mean"),
        mean_output_tokens=("output_tokens", "mean"),
        mean_generation_latency_ms=("generation_latency_ms", "mean"),
        mean_end_to_end_latency_ms=("end_to_end_latency_ms", "mean"))
    summary.to_csv(output_dir / "generation_summary.csv", index=False)


def load_saved_contexts(output_dir, retrieval_rows):
    """Reconstruct retrieved results without loading FAISS or the embedder."""
    def index_name(row):
        if row["configuration"] == "semantic":
            return "semantic"
        if row["configuration"].startswith("adaptive"):
            return f"fixed_{int(row['chunk_size'])}"
        return row["configuration"]

    chunks_by_index = {}
    for name in {index_name(row) for row in retrieval_rows}:
        metadata_path = output_dir / "indexes" / name / "metadata.json"
        if not metadata_path.is_file():
            raise ValueError(f"Missing saved chunk metadata: {metadata_path}")
        raw_chunks = json.loads(metadata_path.read_text(encoding="utf-8"))
        chunks_by_index[name] = {
            value["chunk_id"]: Chunk(**value) for value in raw_chunks
        }

    contexts = {}
    for row in retrieval_rows:
        configuration = row["configuration"]
        chunks = chunks_by_index[index_name(row)]
        chunk_ids, scores = row["retrieved_chunk_ids"], row["similarity_scores"]
        if len(chunk_ids) != len(scores):
            raise ValueError("Saved retrieval chunk IDs and scores have different lengths")
        try:
            contexts[(row["question_id"], configuration)] = [
                {"score": float(score), "chunk": chunks[chunk_id]}
                for chunk_id, score in zip(chunk_ids, scores)
            ]
        except KeyError as exc:
            raise ValueError(f"Saved retrieval references unknown chunk {exc.args[0]!r}") from exc
    return contexts


def generate_answers(args, examples, methods, retrieval_rows, retrieved_contexts, manifest, manifest_path):
    """Generate missing question/configuration pairs and checkpoint each result."""
    generator = QwenGenerator(device=args.resolved_generation_device)
    manifest["generation_model"], manifest["status"] = model_metadata(generator), "generating"
    write_json(manifest_path, manifest)
    generator.generate_answer(examples[0].question,
                              retrieved_contexts[(examples[0].question_id, methods[0])],
                              max_new_tokens=args.max_new_tokens)
    by_key = {(row["question_id"], row["configuration"]): row for row in retrieval_rows}
    generation_path = args.output_dir / "generation_results.csv"
    generation_rows = (pd.read_csv(generation_path).to_dict("records")
                       if generation_path.is_file() else [])
    completed = {(row["question_id"], row["configuration"]) for row in generation_rows}
    if len(completed) != len(generation_rows):
        raise ValueError("Saved generation results contain duplicate question/configuration pairs")
    generation_rng = random.Random(args.seed + 2)
    for index, example in enumerate(examples, start=1):
        print(f"Generation {index}/{len(examples)}", flush=True)
        for configuration in generation_rng.sample(methods, len(methods)):
            key = (example.question_id, configuration)
            if key in completed:
                continue
            results, row = retrieved_contexts[key], by_key[key]
            prompt = generator.tokenizer.apply_chat_template(
                build_generation_prompt(example.question, results), tokenize=False, add_generation_prompt=True)
            prompt_tokens = len(generator.tokenizer.encode(prompt, add_special_tokens=True))
            synchronize(args.resolved_generation_device)
            start = time.perf_counter()
            answer = generator.generate_answer(example.question, results, max_new_tokens=args.max_new_tokens)
            synchronize(args.resolved_generation_device)
            latency = (time.perf_counter() - start) * 1000
            output_tokens = len(generator.tokenizer.encode(answer, add_special_tokens=False))
            generation_rows.append({
                "question_id": example.question_id, "question": example.question,
                "method": row["method"], "configuration": configuration, "chunk_size": row["chunk_size"],
                "generated_answer": answer, "ground_truth": example.answer,
                "answer_exact_match": answer_exact_match(answer, example.answer),
                "answer_token_f1": answer_token_f1(answer, example.answer),
                "retrieved_tokens": row["retrieved_tokens"], "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens, "total_generation_tokens": prompt_tokens + output_tokens,
                "retrieval_latency_ms": row["retrieval_latency_ms"], "generation_latency_ms": latency,
                "end_to_end_latency_ms": row["retrieval_latency_ms"] + latency})
            completed.add(key)
            save_generation(args.output_dir, generation_rows)
    manifest["generation_rows"] = len(generation_rows)


def resolve_device(requested):
    import torch
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def synchronize(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def model_metadata(wrapper):
    model = getattr(wrapper, "model", None)
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "_first_module"):
        config = getattr(getattr(model._first_module(), "auto_model", None), "config", None)
    return {"model_id": getattr(wrapper, "model_name", None),
            "resolved_revision": getattr(config, "_commit_hash", None),
            "device": str(getattr(model, "device", getattr(wrapper, "device", "unknown")))}


def corpus_statistics(documents, retrievers):
    indexes = {}
    for name, retriever in retrievers.items():
        counts = [chunk.token_count for chunk in retriever.chunks]
        digest = hashlib.sha256()
        for chunk in retriever.chunks:
            digest.update(json.dumps([chunk.document_id, chunk.text, chunk.token_count],
                                     ensure_ascii=False).encode("utf-8"))
        indexes[str(name)] = {"chunks": len(counts), "total_tokens": sum(counts),
                              "mean_chunk_tokens": statistics.mean(counts) if counts else 0,
                              "max_chunk_tokens": max(counts, default=0),
                              "content_sha256": digest.hexdigest()}
    return {"documents": len(documents),
            "sentences": sum(len(document.sentences) for document in documents), "indexes": indexes}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--calibration-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cost-weight", type=float, default=0.0005,
                        help="Fixed weight when --calibration-size is 0")
    parser.add_argument("--cost-weights", default="0,0.0001,0.0005,0.001",
                        help="Comma-separated calibration sweep")
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--semantic-max-tokens", type=int, default=512)
    parser.add_argument("--semantic-threshold", type=float, default=0.7)
    parser.add_argument("--retrieval-repeats", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--generation-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--generation-sample-size", type=int, help="Generate for the first N sampled evaluation IDs")
    parser.add_argument("--output-dir", type=Path, default=Path("results/adaptive_experiment"))
    parser.add_argument("--generation", action="store_true", help="Generate answers for every method")
    parser.add_argument("--resume-generation", action="store_true",
                        help="Resume an interrupted generation phase from --output-dir")
    args = parser.parse_args()
    for name in ("sample_size", "top_k", "retrieval_repeats", "semantic_max_tokens", "max_new_tokens"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.generation_sample_size is not None:
        if not args.generation:
            parser.error("--generation-sample-size requires --generation")
        if not 0 < args.generation_sample_size <= args.sample_size:
            parser.error("--generation-sample-size must be positive and no larger than --sample-size")
    if args.calibration_size < 0:
        parser.error("--calibration-size cannot be negative")
    if any(size <= 0 for size in args.chunk_sizes) or len(set(args.chunk_sizes)) != len(args.chunk_sizes):
        parser.error("--chunk-sizes must be positive and distinct")
    args.chunk_sizes.sort()
    if not math.isfinite(args.cost_weight) or args.cost_weight < 0:
        parser.error("--cost-weight must be finite and non-negative")
    try:
        args.cost_weights = sorted(set(float(value) for value in args.cost_weights.split(",")))
    except ValueError:
        parser.error("--cost-weights must be comma-separated numbers")
    if any(not math.isfinite(weight) or weight < 0 for weight in args.cost_weights):
        parser.error("--cost-weights must be finite and non-negative")
    if not 0 <= args.semantic_threshold <= 1:
        parser.error("--semantic-threshold must be between 0 and 1")
    if args.resume_generation and not args.generation:
        parser.error("--resume-generation requires --generation")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())) and not args.resume_generation:
        parser.error("Output artifacts already exist; select a fresh --output-dir")
    if args.resume_generation and not args.output_dir.is_dir():
        parser.error("--resume-generation requires an existing --output-dir")
    try:
        args.resolved_device = resolve_device(args.device)
        args.resolved_generation_device = resolve_device(args.generation_device) if args.generation else None
    except ValueError as exc:
        parser.error(str(exc))
    return args


def resume_generation(args):
    manifest_path = args.output_dir / "run_manifest.json"
    retrieval_path = args.output_dir / "retrieval_results.json"
    if not manifest_path.is_file() or not retrieval_path.is_file():
        raise ValueError("Resume requires run_manifest.json and retrieval_results.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") not in {"retrieval_complete", "generating"}:
        raise ValueError(f"Cannot resume a run with status {manifest.get('status')!r}")
    saved = manifest["arguments"]
    saved_generation_size = saved.get("generation_sample_size") or saved["sample_size"]
    generation_size = args.generation_sample_size or saved_generation_size
    if generation_size > saved_generation_size:
        raise ValueError("Resume generation size cannot exceed the saved generation cohort")
    examples, _ = load_hotpotqa(sample_size=saved["sample_size"], seed=saved["seed"], split=saved["split"])
    examples = examples[:generation_size]
    expected_ids = manifest["dataset"]["generation_question_ids"][:generation_size]
    if [example.question_id for example in examples] != expected_ids:
        raise ValueError("Loaded generation questions do not match the saved manifest")
    manifest["arguments"]["generation_sample_size"] = generation_size
    manifest["dataset"]["generation_question_ids"] = expected_ids
    generation_path = args.output_dir / "generation_results.csv"
    if generation_path.is_file():
        completed_ids = set(pd.read_csv(generation_path)["question_id"])
        if not completed_ids.issubset(expected_ids):
            raise ValueError("Saved generation results extend beyond the requested resume cohort")
    args.seed = saved["seed"]
    args.max_new_tokens = saved["max_new_tokens"]
    retrieval_rows = json.loads(retrieval_path.read_text(encoding="utf-8"))
    methods = list(dict.fromkeys(row["configuration"] for row in retrieval_rows))
    contexts = load_saved_contexts(args.output_dir, retrieval_rows)
    generate_answers(args, examples, methods, retrieval_rows, contexts, manifest, manifest_path)
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)


def main() -> None:
    args = parse_args()
    if args.resume_generation:
        resume_generation(args)
        return
    examples, documents = load_hotpotqa(sample_size=args.sample_size, seed=args.seed, split=args.split)
    eval_ids = [example.question_id for example in examples]
    calibration_examples, calibration_documents = (load_hotpotqa(
        sample_size=args.calibration_size, seed=args.seed + 1, split="train", exclude_question_ids=eval_ids,
    ) if args.calibration_size else ([], []))
    calibration_ids = [example.question_id for example in calibration_examples]
    for name, ids in (("evaluation", eval_ids), ("calibration", calibration_ids)):
        if len(ids) != len(set(ids)) or any(not question_id for question_id in ids):
            raise ValueError(f"{name} question IDs must be unique and nonempty")
    if set(eval_ids) & set(calibration_ids):
        raise ValueError("Calibration and evaluation question IDs overlap")
    if not examples or not documents:
        raise ValueError("Evaluation questions and corpus must be nonempty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("torch", "transformers", "sentence-transformers", "datasets", "faiss-cpu", "numpy", "pandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    root = Path(__file__).resolve().parents[1]
    source_paths = [Path(__file__).resolve(), *sorted((root / "src").glob("*.py"))]
    generation_examples = examples[:args.generation_sample_size] if args.generation else []
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "initializing",
        "arguments": vars(args), "python_version": sys.version, "package_versions": versions,
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in source_paths},
        "dataset": {"id": "hotpotqa/hotpot_qa", "configuration": "distractor",
                    "evaluation_split": args.split, "evaluation_question_ids": eval_ids,
                    "calibration_split": "train" if calibration_ids else None,
                    "calibration_question_ids": calibration_ids,
                    "generation_question_ids": [example.question_id for example in generation_examples]},
        "measurement": {"retrieval_repeats": args.retrieval_repeats, "retrieval_statistic": "median",
                        "method_order": "seeded random permutation per question and repeat",
                        "retrieval_warmup": "one unmeasured call per method",
                        "generation_warmup": "one unmeasured call" if args.generation else None,
                        "retrieval_includes_query_embedding": True,
                        "end_to_end_latency": "median retrieval + measured generation; excludes model loading/indexing",
                        "token_cost_proxy": "retrieved BGE tokens and generation Qwen prompt/output tokens; no monetary price"},
    }
    manifest_path = args.output_dir / "run_manifest.json"
    write_json(manifest_path, manifest)
    print(f"Loaded {len(examples)} {args.split} questions and {len(documents)} pooled documents", flush=True)
    embedder = BGEEmbedder(device=args.resolved_device)
    manifest["embedding_model"] = model_metadata(embedder)

    def fixed_indexes(corpus, directory):
        return {size: build_retriever(chunk_documents(corpus, embedder.tokenizer, chunk_size=size),
                                      embedder, directory, f"fixed_{size}") for size in args.chunk_sizes}

    selected_weight = args.cost_weight
    if calibration_examples:
        calibration_retrievers = fixed_indexes(calibration_documents, args.output_dir / "calibration_indexes")
        manifest["calibration_corpus"] = corpus_statistics(calibration_documents, calibration_retrievers)
        selected_weight, calibration_rows, calibration_summary = calibrate(
            calibration_examples, calibration_retrievers, embedder, args.top_k, args.cost_weights)
        write_json(args.output_dir / "calibration_results.json", calibration_rows)
        pd.DataFrame(calibration_rows).to_csv(args.output_dir / "calibration_results.csv", index=False)
        calibration_summary.to_csv(args.output_dir / "calibration_summary.csv", index=False)
        del calibration_retrievers
    manifest["calibration"] = {"selected_cost_weight": selected_weight,
                               "selection_rule": "maximize mean recall, minimize mean tokens, minimize weight" if calibration_ids else "explicit fixed weight",
                               "evaluation_labels_used": False}
    manifest["status"] = "calibrated"
    write_json(manifest_path, manifest)
    print(f"Selected cost weight: {selected_weight}", flush=True)
    fixed_retrievers = fixed_indexes(documents, args.output_dir / "indexes")
    semantic_chunks = semantic_chunk_documents(documents, embedder, SemanticChunkingConfig(
        similarity_threshold=args.semantic_threshold, max_tokens=args.semantic_max_tokens))
    semantic_retriever = build_retriever(semantic_chunks, embedder, args.output_dir / "indexes", "semantic")
    manifest["evaluation_corpus"] = corpus_statistics(documents, {**fixed_retrievers, "semantic": semantic_retriever})
    routers = {"adaptive": AdaptiveRouter(fixed_retrievers, embedder, args.top_k, selected_weight),
               "adaptive_similarity_only": AdaptiveRouter(fixed_retrievers, embedder, args.top_k, 0.0)}
    methods = [*(f"fixed_{size}" for size in fixed_retrievers), *routers, "semantic"]

    def retrieve(configuration, question):
        if configuration in routers:
            decision = routers[configuration].route(question)
            return configuration, decision.chunk_size, decision.results
        if configuration == "semantic":
            return "semantic", None, semantic_retriever.search(question, embedder, args.top_k)
        size = int(configuration.removeprefix("fixed_"))
        return "fixed", size, fixed_retrievers[size].search(question, embedder, args.top_k)

    for configuration in methods:
        retrieve(configuration, examples[0].question)
    rows, retrieved_contexts = [], {}
    rng = random.Random(args.seed)
    for index, example in enumerate(examples, start=1):
        print(f"Retrieval {index}/{len(examples)}", flush=True)
        timings, latest = {configuration: [] for configuration in methods}, {}
        for _ in range(args.retrieval_repeats):
            for configuration in rng.sample(methods, len(methods)):
                synchronize(args.resolved_device)
                start = time.perf_counter()
                latest[configuration] = retrieve(configuration, example.question)
                synchronize(args.resolved_device)
                timings[configuration].append((time.perf_counter() - start) * 1000)
        for configuration in methods:
            method, size, results = latest[configuration]
            row = retrieve_metrics(example, results, statistics.median(timings[configuration]), method, size, configuration)
            row["retrieval_latency_samples_ms"] = timings[configuration]
            rows.append(row)
            retrieved_contexts[(example.question_id, configuration)] = results
        save_retrieval(args.output_dir, rows)
    manifest["status"], manifest["retrieval_rows"] = "retrieval_complete", len(rows)
    write_json(manifest_path, manifest)
    print(retrieval_summary(rows).to_string(index=False), flush=True)

    if args.generation:
        # Generation only needs the checkpointed rows and retrieved contexts.
        # Release BGE-M3 and the FAISS-backed retrievers before loading Qwen so
        # memory-constrained machines do not page both model stacks at once.
        del routers, fixed_retrievers, semantic_retriever, semantic_chunks
        del embedder, retrieve, fixed_indexes
        gc.collect()
        generate_answers(args, generation_examples, methods, rows, retrieved_contexts, manifest, manifest_path)
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
