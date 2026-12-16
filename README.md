# Team 14 — Cost-Aware Adaptive RAG

This repository contains the reproducible retrieval and adaptive-routing experiments for Team 14's CSC 803 research project. The implementation uses HotpotQA distractor contexts, fixed chunk sizes of 256, 512, and 1024 tokens, semantic chunking, BGE-M3 embeddings, FAISS inner-product indexes, a cost-aware adaptive router, and optional Qwen answer generation.

The research investigates whether adaptive chunk-size selection can improve the trade-off between retrieval quality, token usage, and response latency compared to fixed-size retrieval approaches.

This is a development baseline, not an official HotpotQA benchmark implementation. The initial sample is small and the corpus is a pooled, deduplicated collection of contexts attached to the selected questions. Answers and supporting-fact annotations are retained only as evaluation metadata and are never included in indexed text.

The [research report](docs/final_report.md) explains the methods, measurements, and conclusions; the [related-work review](literature/related_work.md) distinguishes this heuristic from learned approaches such as MoG and SmartChunk. The controlled workflow below uses corrected sentence-coverage evaluation and separates cost-weight calibration from evaluation. The original pilot artifacts remain unchanged and are labeled historical below.

## Controlled evaluation workflow

Use Python 3.11 and `requirements-evaluation.txt` for the pinned evaluation environment. `requirements.txt` remains suitable for general development but permits newer package versions. After activating an environment, run:

```bash
python -m pip install -r requirements-evaluation.txt
python scripts/run_adaptive_experiment.py \
  --split validation \
  --sample-size 200 \
  --seed 14 \
  --calibration-size 50 \
  --chunk-sizes 256 512 1024 \
  --retrieval-repeats 3 \
  --generation \
  --generation-sample-size 50 \
  --output-dir results/heldout_comparison_200
```

Use a fresh output directory for each run. Calibration uses a separate training-question sample and its own pooled corpus, with question IDs kept disjoint from evaluation. The weight grid defaults to `0,0.0001,0.0005,0.001`; selection first maximizes mean supporting-fact recall, then minimizes mean retrieved tokens, then chooses the smaller weight. Including zero permits calibration to favor no token penalty. Evaluation labels do not select the weight.

All six configurations share the evaluation corpus and top-five retrieval: three fixed indexes, the calibrated router, the zero-weight router, and semantic chunking. Generation compares all six on the same first 50 sampled evaluation IDs. The seed controls the shuffled sample; these are not the original dataset's first 50 records.

Each retrieval method is warmed up and method order is randomized across questions and repetitions. Per-question retrieval latency is the median of the repetitions. Generation is warmed up and its method order randomized; its latency is measured separately. Model loading and index construction are excluded from query latency. Use `--device cpu --generation-device cpu` to force CPU execution, or `cuda` when supported. Omitting `--generation` runs retrieval alone.

For an optional shorter-chunk sensitivity experiment, add `--chunk-sizes 64 128 256` and choose another output directory. To evaluate a specified penalty without calibration, use `--calibration-size 0 --cost-weight 0.0005`.

| Artifact | Purpose |
|---|---|
| `run_manifest.json` | Configuration, provenance, sampled IDs, corpus statistics, and run status |
| `calibration_results.json`, `.csv` | Training-only weight comparisons |
| `calibration_summary.csv` | Weight selection evidence |
| `retrieval_results.json`, `.csv` | Question-level retrieval measurements |
| `retrieval_summary.csv` | Whole-method aggregates, including all routing decisions |
| `generation_results.csv` | Answers, normalized scores, and generation measurements |
| `generation_summary.csv` | Answer-quality and generation-cost summaries |
| `indexes/` | Local FAISS files and chunk provenance |

`method` identifies `fixed`, `adaptive`, `adaptive_similarity_only`, or `semantic`; `configuration` distinguishes fixed limits such as `fixed_256`. Router summaries aggregate all selected chunk sizes. Custom result directories are ignored by default; explicitly retain their JSON/CSV files when sharing a run, while leaving generated indexes excluded.

Supporting-fact recall now requires full coverage of a labeled source sentence. Token fragments may jointly cover a sentence only within the same document variant. This prevents a small fragment from receiving credit for the entire fact. Historical metadata without token spans retains its original interpretation, so historical recall is not a measurement of this corrected criterion.

Retrieved BGE-token counts measure context size. Qwen prompt/output counts characterize generation workload separately; neither is a monetary-cost estimate. Normalized exact match and token-F1 are local lexical metrics rather than the full official HotpotQA scoring protocol.

## Repository layout

```text
.
├── notebooks/
│   ├── 01_baseline_512.ipynb
│   ├── 02_fixed_size_indexes.ipynb
│   └── 03_AI_Generation_&_Semantic_Chunking.ipynb
├── src/
│   ├── chunking.py       # Token-based chunking and source-sentence metadata
│   ├── data.py           # HotpotQA loading and corpus preparation
│   ├── embeddings.py     # BGE-M3 wrapper
│   ├── evaluation.py     # Lightweight retrieval metrics
│   ├── generation.py     # Lazy Qwen answer-generation wrapper
│   ├── retrieval.py      # FAISS index construction and search
│   ├── router.py         # Cost-aware routing across chunk-size indexes
│   └── semantic_chunking.py # Embedding-based semantic chunking
├── tests/
├── scripts/run_adaptive_experiment.py
├── docs/final_report.md
├── literature/related_work.md
├── requirements-evaluation.txt # Pinned evaluation dependencies
├── indexes/              # Local generated indexes; ignored by Git
└── results/
    ├── fixed_size_retrieval_results.csv
    ├── fixed_size_retrieval_results.json
    └── fixed_size_retrieval_summary.csv
```

## Colab-first setup

Google Colab is the primary environment for model and dataset work. Local IDEs are used for editing and testing the reusable Python modules. The notebooks mount Google Drive and write generated indexes, metadata, and retrieval outputs there so they survive runtime resets.

1. Push or clone this repository to GitHub.
2. Open the relevant notebook in Colab: `01` for the original baseline, `02` for fixed-size experiments, or `03` for generation and semantic chunking.
3. Set `GITHUB_REPO_URL` in the setup cell to your repository URL, or upload/open the notebook from an already-cloned checkout.
4. Run the cells in order and approve the Google Drive mount.

The notebooks select CUDA when `torch.cuda.is_available()` is true and otherwise use CPU. They also place Hugging Face caches under the Drive project directory. This avoids downloading models or datasets during local development.

## Local setup

Python 3.10+ is recommended. Create an environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Windows PowerShell, activate the environment using:

```powershell
.\.venv\Scripts\Activate.ps1
```

`faiss-cpu`, `sentence-transformers`, and the Hugging Face packages may download model or package assets. No download is performed by the repository tests. The first baseline run downloads the HotpotQA dataset and `BAAI/bge-m3` model into the configured Colab/Drive cache, so run it only when network access and sufficient Drive space are available. A GPU is helpful but not required; BGE-M3 inference and indexing can run on CPU, albeit slowly.

## Run the baseline

The original baseline notebook is the primary Colab demonstration. It loads a deterministic 50-question HotpotQA distractor sample, builds a pooled document corpus, chunks documents at 512 tokenizer tokens, generates normalized BGE-M3 embeddings, builds and saves a FAISS index plus JSON metadata, and retrieves the top five chunks for a question.

The index is saved as `hotpotqa_512/index.faiss` with `metadata.json` under the Drive artifact directory, and retrieval output is saved as JSON.

### Milestone 1 output format

The baseline demonstrates evidence retrieval. The optional generation workflow in notebook 03 uses the retrieved evidence to produce a grounded answer.

```text
Input question
Which university did the author of a particular book attend?

Retrieved evidence
Chunk 1 — Wikipedia article | Rank 1
Relevant paragraph about the author's education...

Chunk 2 — Wikipedia article | Rank 2
Relevant paragraph about the book and author...
```

The notebook prints the actual question, rank, similarity score, title, chunk ID, token count, and retrieved text after the Colab pipeline runs.

For an offline smoke test, use `WhitespaceTokenizer` and synthetic embeddings from the tests. That checks parsing, chunk boundaries, and metadata without downloading anything.

## Historical fixed-size retrieval experiments

The results in this section were recorded before token-span coverage validation and the controlled timing protocol. Their recall values use the legacy sentence-coverage interpretation.

The fixed-size retrieval experiments extend the original 512-token baseline by constructing and evaluating three separate FAISS indexes using chunk sizes of 256, 512, and 1024 tokens.

The purpose of these experiments is to establish fixed-size retrieval baselines for comparison with the proposed adaptive chunk-routing approach.

### Experimental configuration

| Component | Configuration |
|---|---|
| Dataset | HotpotQA distractor |
| Dataset split | Train |
| Sample size | 50 questions |
| Random seed | 14 |
| Pooled documents | 492 |
| Chunk sizes | 256, 512, 1024 tokens |
| Embedding model | BAAI/bge-m3 |
| Embedding dimensions | 1024 |
| Vector index | FAISS IndexFlatIP |
| Retrieval method | Top-5 similarity search |
| Execution environment | Google Colab |
| GPU | NVIDIA T4 |
| Artifact storage | Google Drive |

All three configurations use the same dataset sample, document corpus, embedding model, and retrieval settings to maintain consistency across the experiments.

### Chunk-size analysis

| Metric | 256 tokens | 512 tokens | 1024 tokens |
|---|---:|---:|---:|
| Total chunks | 536 | 492 | 492 |
| Minimum chunk length | 9 | 13 | 13 |
| Maximum chunk length | 255 | 487 | 487 |
| Average chunk length | 125.30 | 136.50 | 136.50 |
| Total chunk tokens | 67,159 | 67,159 | 67,159 |

The 256-token configuration produced more chunks because some documents exceeded its token limit.

The 512-token and 1024-token configurations produced identical chunk contents because the documents in the pilot corpus did not exceed the 512-token limit.

### Evaluation metrics

- Legacy supporting-fact recall@5: The proportion of labeled supporting facts credited by the earlier source-sentence-index metadata. A partial long-sentence fragment could receive full credit; new experiments use complete token-span coverage.
- Retrieved token count: The total number of tokenizer tokens contained in the retrieved chunks.
- Retrieval latency: The elapsed time required to embed the query and perform the FAISS similarity search.
- Answer exact match and token-F1: Normalized answer-quality metrics available for the Qwen generation phase.

### Experimental results

| Metric | 256 tokens | 512 tokens | 1024 tokens |
|---|---:|---:|---:|
| Questions evaluated | 50 | 50 | 50 |
| Mean supporting-fact recall@5 | 0.925 | 0.925 | 0.925 |
| Mean retrieved tokens | 595.20 | 626.46 | 626.46 |
| Mean retrieval latency (ms) | 70.73 | 56.41 | 55.80 |

### Key findings

- All three fixed-size configurations achieved a mean supporting-fact recall@5 of 92.5%.
- Question-level comparisons showed identical supporting-fact recall across all 50 evaluated questions.
- The 256-token configuration reduced mean retrieved token usage by approximately 4.99% compared to the 512-token and 1024-token configurations without reducing measured supporting-fact recall.
- The 256-token configuration recorded higher mean retrieval latency despite retrieving fewer tokens.
- The 512-token and 1024-token configurations produced identical chunk contents and retrieved token counts in the pilot experiment.
- The current results establish fixed-size retrieval baselines but do not demonstrate an advantage from adaptive routing.

### Experimental artifacts

The implementation and experimental outputs are available in the following files:

- [Fixed-size retrieval notebook](notebooks/02_fixed_size_indexes.ipynb)
- [Detailed retrieval results (CSV)](results/fixed_size_retrieval_results.csv)
- [Detailed retrieval results (JSON)](results/fixed_size_retrieval_results.json)
- [Retrieval summary (CSV)](results/fixed_size_retrieval_summary.csv)

The detailed results contain 150 retrieval evaluations, representing 50 questions evaluated across three chunk-size configurations.

Generated FAISS indexes and associated metadata are stored in Google Drive and are not committed to GitHub.

## Adaptive routing and generation

`AdaptiveRouter` evaluates the available chunk-size indexes for a query and selects the index that maximizes retrieval confidence minus a configurable retrieved-token cost penalty. It is intentionally transparent and serves as a reproducible routing baseline rather than a trained policy.

The similarity-only adaptive baseline is a zero-cost-weight ablation of the same router, used to isolate the effect of the token penalty. It sets `cost_weight=0.0` and selects the index with the highest top retrieval similarity score; ties favor the smaller chunk size. Both adaptive methods use the same 256-, 512-, and 1024-token indexes, embedding model, top-k, and retrieval evaluation metrics. Both search all candidate indexes before selecting a result. This baseline is not a reproduction of an external adaptive routing method.

In the retrieval outputs, `adaptive` identifies the configurable cost-aware router and `adaptive_similarity_only` identifies the zero-weight baseline. With calibration enabled, the training-only weight selection determines the adaptive penalty and may select zero. With calibration disabled, `--cost-weight` specifies the penalty and defaults to `0.0005`. The controlled runner evaluates answer generation for all configurations on the same question subset.

`semantic_chunking.py` provides embedding-based sentence-boundary chunking with a hard token limit. `QwenGenerator` in `generation.py` lazily loads `Qwen/Qwen2.5-1.5B-Instruct` and generates an answer from retrieved chunks. Both components avoid model loading during import, so they can be unit tested offline.

The notebook implementation in `03_AI_Generation_&_Semantic_Chunking.ipynb` remains useful for Colab demonstrations. Its saved outputs document the historical workflow. The reusable source modules and command-line runner are the canonical implementation for the corrected evaluation; rerunning a notebook can change its legacy outputs.

For a reproducible command-line run after installing `requirements.txt`, use:

```bash
python scripts/run_adaptive_experiment.py --split validation --sample-size 50 --generation --output-dir results/adaptive_comparison_new
```

Specify a fresh `--output-dir` for each run. The script rejects an output location containing its existing result files or index artifacts to protect earlier runs. It writes fixed-index, semantic-index, adaptive-routing, retrieval-summary, and optional generation artifacts in the chosen directory.

If generation is interrupted after retrieval has completed, resume from its last
saved question/method pair without rebuilding indexes or repeating finished
answers:

```bash
python scripts/run_adaptive_experiment.py \
  --generation \
  --resume-generation \
  --generation-sample-size 25 \
  --output-dir results/heldout_comparison_200
```

Omit `--generation-sample-size` to retain the original cohort. A smaller value
can shorten an interrupted run when no completed rows fall outside that cohort.
Resume mode validates the saved manifest and sampled question IDs, reconstructs
the retrieved contexts from index metadata, and keeps the original seed and
generation limit. It is accepted only for runs whose manifest status is
`retrieval_complete` or `generating`.

### Historical local CPU pilot results

The earlier command-line runner was executed on the deterministic 50-question training sample with BGE-M3 on CPU. These historical results use legacy sentence-coverage metadata and preliminary timing:

| Method | Questions | Supporting-fact recall@5 | Mean retrieved tokens | Mean retrieval latency (ms) |
|---|---:|---:|---:|---:|
| Fixed 256 | 50 | 0.925 | 595.20 | 82.02 |
| Fixed 512 | 50 | 0.925 | 626.46 | 81.65 |
| Fixed 1024 | 50 | 0.925 | 626.46 | 82.94 |
| Adaptive | 50 | 0.925 | 595.06 | 82.00 |
| Semantic | 50 | 0.780 | 166.76 | 82.06 |

The adaptive router selected 256-token retrieval for 49 questions and 512-token retrieval for one question. Its mean token reduction relative to fixed 256 was only 0.14 tokens, approximately 0.024%. Semantic chunking used substantially fewer retrieved tokens in this pilot but had lower legacy supporting-fact recall.

A 50-question Qwen generation run was also executed using the adaptive retrieval context:

| Metric | Result |
|---|---:|
| Questions evaluated | 50 |
| Normalized exact match | 0.280 |
| Token-F1 | 0.426 |
| Mean generation latency | 1,171.30 ms |

These figures are still pilot results because the corpus is pooled from a small development sample and the generation model was not tuned.

The complete machine-readable outputs are available here:

- [Adaptive retrieval summary](results/adaptive_experiment/retrieval_summary.csv)
- [Adaptive retrieval results](results/adaptive_experiment/retrieval_results.csv)
- [Qwen generation results](results/adaptive_generation_50/generation_results.csv)
- [Qwen run retrieval summary](results/adaptive_generation_50/retrieval_summary.csv)

## HotpotQA compatibility

Two compatibility fixes were implemented in `src/data.py`:

- Updated the dataset identifier to `hotpotqa/hotpot_qa`.
- Added support for dictionary-based context formatting while preserving support for the original list-based format.

The fixed-size retrieval notebook retains the temporary compatibility code cell used during the original Colab experiment to preserve the experimental workflow.

## Testing

Install `pytest` if it is not already available, then run:

```bash
python -m pytest -q
```

The tests cover the local data schema, fixed and semantic chunk boundaries, source metadata, adaptive routing decisions, prompt construction, and a dependency-free retrieval metadata path.

An additional test verifies dictionary-based HotpotQA context parsing.

Historical verification of the similarity-only changes used Google Colab CPU with `faiss-cpu` 1.16.0: targeted tests passed (6 passed), the then-current suite passed (16 passed), and local router tests passed (3 passed). The Colab checkout used base commit `8cc1d4f` with three changed Python files transferred for testing. Run the command above to verify the expanded current suite, which also covers complete-sentence coverage and the controlled experiment workflow.

Model downloads, BGE-M3 inference, HotpotQA network loading, and FAISS persistence are not run automatically.

## Reproducibility and limitations

- The sample seed, model name, chunk sizes, top-k, and corpus policy are recorded in the notebooks.
- The corpus is pooled from distractor contexts for the sampled questions; this must be reported alongside any result.
- Historical experiments use a 50-question development sample; the controlled workflow supports larger held-out samples. Neither protocol is an official HotpotQA benchmark.
- The 512-token and 1024-token configurations produced identical chunk contents in the original pilot. New runs record corpus and index statistics to assess this limitation.
- Supporting-fact recall measures evidence coverage and does not directly measure generated answer accuracy.
- Retrieved token count is used as a proxy for context cost rather than actual monetary cost.
- Historical latency measurements used a fixed evaluation order. The controlled protocol warms up methods, randomizes order, and repeats retrieval timings; results still describe the measured machine and workload.
- The original notebook outputs were generated using the temporary compatibility fixes. The reusable source modules are covered by local unit tests, but the model-heavy notebooks must still be rerun in Colab after dependency or model changes.
- The adaptive router is a transparent score/cost heuristic, not a learned policy. Its weight is selected on calibration data separate from evaluation. It probes all candidate indexes, so its objective penalizes retrieved-context size rather than router compute latency.

## Interpretation and research scope

A positive adaptive advantage is a hypothesis. Equivalent or worse results remain valid research outcomes and must be considered alongside recall and answer quality. A held-out split separates calibration from evaluation but does not remove the sampled-corpus constraint. Longer-document datasets, learned routing, and a cheaper first-stage selector are extensions beyond the present heuristic comparison, not prerequisites for reporting its measured outcome.
