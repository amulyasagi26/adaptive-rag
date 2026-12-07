# Related work on adaptive retrieval granularity

This project studies whether a transparent query-time routing rule can reduce retrieved context while preserving evidence coverage and answer quality. Three related approaches motivate the comparison, but their mechanisms, datasets, and evaluation metrics differ. None is reproduced by this repository.

## Query-dependent granularity selection

Zhong et al.'s **Mix-of-Granularity (MoG)** learns query-dependent weights for retrieval granularities using soft-label supervision. Its graph extension, MoGG, assembles context from graph neighbors. The paper evaluates medical question answering on MMLU-Med, MedQA-US, MedMCQA, PubMedQA, and BioASQ using MedCorp knowledge sources, with answer exact-match accuracy as the principal downstream measure. It prioritizes retrieval quality and also analyzes computational overhead. Our method instead selects one fixed-size index using an untrained similarity-minus-token-cost rule; it does not learn MoG's weights or construct MoGG graphs. [Zhong et al., COLING 2025](https://aclanthology.org/2025.coling-main.384/), [method and evaluation](https://arxiv.org/html/2406.00456v2).

Zhang et al.'s **SmartChunk Retrieval** combines a learned query planner with a learned chunk-embedding compressor. Its STITCH reinforcement-learning procedure trains planning across abstraction levels. Evaluation includes NarrativeQA, QASPER, QuALITY, Natural Questions, and NewsQA, and measures retrieval quality, answer quality, monetary cost, and latency. Our router has neither learned planning nor embedding compression. Its token-count objective is a context-cost proxy; it does not reproduce SmartChunk's monetary-cost analysis. [Zhang et al., SmartChunk Retrieval, arXiv:2602.22225](https://arxiv.org/html/2602.22225v1).

## Document-dependent chunk construction

De Moura Júnior, Lelong, and Blangero's **Adaptive Chunking** selects a chunking strategy separately for each document using five intrinsic metrics: reference completeness, intrachunk cohesion, document contextual coherence, block integrity, and size compliance. Selection occurs during indexing. Its evaluation uses a corpus of legal, technical, and social-science PDFs and measures retrieval completeness and answer correctness with an LLM judge. This differs from selecting a retrieval index for each query and from counting fully covered HotpotQA supporting sentences. [De Moura Júnior et al., LREC 2026](https://aclanthology.org/2026.lrec-1.903/), [full paper](https://aclanthology.org/2026.lrec-1.903.pdf).

The semantic baseline in this repository splits at low cosine similarity between adjacent sentence embeddings and enforces a token limit. It tests a different way of constructing chunks; it is not the document-level method-selection framework above. Keeping that baseline separate from query-time routing makes the comparison interpretable.

## Dataset and scope

**HotpotQA** supplies multi-hop questions and sentence-level supporting facts. Its official distractor setting provides ten paragraphs per question, while its fullwiki setting requires retrieval across Wikipedia. This repository pools and deduplicates the contexts of sampled questions, so its scores are sample-based experimental results rather than official benchmark scores. [Yang et al., EMNLP 2018](https://aclanthology.org/D18-1259/), [official dataset description](https://hotpotqa.github.io/).

The source questions were collected using introductory Wikipedia paragraphs. Consequently, short documents can make large candidate chunk limits produce identical contents. Increasing sample size or changing to a fullwiki configuration does not by itself guarantee different chunk granularities. A smaller-size sensitivity experiment can test this issue while retaining the supplied passages. Using full articles would be a separate corpus experiment and would require remapping supporting-fact sentence positions. [Original paper](https://aclanthology.org/D18-1259.pdf), [processed Wikipedia format](https://hotpotqa.github.io/wiki-readme.html).

## Position of this project

The contribution is an inspectable experimental comparison of fixed-size retrieval, semantic chunking, similarity-only routing, and token-penalized routing under shared embeddings and retrieval settings. The zero-weight router is an ablation of our heuristic, not an external learned baseline. Held-out calibration tests the penalty without using evaluation labels to choose it. A positive adaptive advantage is a hypothesis: equivalent or worse results remain informative and must be reported without claiming superiority over the related methods.
