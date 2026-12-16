# Cost-Aware Adaptive RAG

Team 14 · CSC 803 research project

## Abstract

This project investigates whether query-dependent retrieval granularity can reduce the amount of context supplied to a language model while preserving evidence coverage and answer quality. It implements fixed-size and semantic chunking, dense retrieval, and a transparent router that balances retrieval similarity against retrieved token count. The cost-aware router is compared with a zero-penalty version of the same rule. The original 50-question development pilot established a working retrieval and generation pipeline, but offered almost no advantage over the best fixed-size baseline. The evaluation protocol therefore separates cost-weight calibration from evaluation, checks sentence coverage precisely, and measures answer quality across retrieval methods. The research question concerns an empirical quality–context trade-off; a benefit from adaptive routing is not assumed.

## Research question

For a fixed question set, embedding model, and retrieval depth, does selecting a chunk-size index per query preserve supporting evidence and generated-answer quality while reducing retrieved tokens relative to fixed-size retrieval? A second question is whether a token penalty improves on similarity-only routing. Semantic chunking provides a comparison based on content boundaries rather than selecting among fixed token limits.

Context size and latency are different objectives. Reducing retrieved tokens can shorten a generation prompt, but the router searches every candidate index. It therefore incurs retrieval work that a fixed-index method does not. Neither token reduction nor local execution time is a direct measure of monetary savings.

## Dataset and experimental setting

HotpotQA contains multi-hop questions, reference answers, and supporting facts identified by article title and sentence number. The official distractor task supplies ten paragraphs per question. The repository builds a pooled corpus from all supplied contexts for its sampled questions and deduplicates identical title-and-sentence pairs. Questions, reference answers, and supporting-fact labels are not inserted into document text. [Yang et al., 2018](https://aclanthology.org/D18-1259/), [official task description](https://hotpotqa.github.io/).

Pooling changes the retrieval problem: a question competes against contexts from other sampled questions, but the corpus is still constructed from those questions' supplied evidence and distractors. The experiment is not a full-Wikipedia search benchmark. Calibration and evaluation must use disjoint question IDs, and the corpus policy must remain explicit when interpreting held-out results.

The original candidate limits are 256, 512, and 1024 tokens. BAAI/bge-m3 supplies normalized 1024-dimensional embeddings. FAISS IndexFlatIP performs exact inner-product search, with five retrieved chunks per method. Normalized embeddings make the inner product a cosine-similarity score. Optional answer generation uses Qwen/Qwen2.5-1.5B-Instruct with the same context-grounded prompt across retrieval methods and deterministic decoding.

## Methods

### Fixed-size retrieval

The fixed chunker groups consecutive sentences under a token limit without overlap. A sentence longer than the limit is split into token fragments. Each fragment retains its original document, sentence number, and token span so evaluation can determine whether retrieval covers the complete sentence. A separate index is built for each candidate limit.

### Semantic chunking

Adjacent sentence embeddings determine semantic boundaries. A boundary is inserted when cosine similarity falls below 0.7, subject to a hard maximum of 512 tokens. Sentences longer than the maximum are split with the same provenance requirements as fixed chunks. This baseline changes segmentation before retrieval; it does not route queries among multiple indexes.

### Adaptive routing and its ablation

Let \(G\) be the candidate chunk limits, \(R_g(q)\) the top-five results for question \(q\) from index \(g\), \(s_g(q)\) its highest retrieval similarity, and \(T_g(q)\) the sum of retrieved chunk tokens. The router selects

\[
g^*(q) = \underset{g\in G}{\operatorname{argmax}}\;[s_g(q)-\lambda T_g(q)].
\]

Exact ties favor the smaller candidate limit. The query is embedded once per routing operation, and all candidate indexes are searched. `adaptive_similarity_only` uses \(\lambda=0\); `adaptive` uses the nonnegative penalty selected on calibration data, which may also be zero. Top-hit similarity is a heuristic confidence signal, not a calibrated probability that all supporting facts were retrieved.

The router has no learned policy or chunk compressor. It is distinct from MoG's soft-label-trained granularity weights, SmartChunk's trained planner and compressor, and Adaptive Chunking's document-level method selection. The accompanying [related-work review](../literature/related_work.md) describes those distinctions and their different evaluation settings.

### Generation

Retrieved titles and text form the context of a shared Qwen prompt. The instruction asks for a brief answer grounded only in that context, with an explicit inability-to-answer response when evidence is absent. Greedy decoding uses no sampling and a limit of 150 new tokens. Generating an answer from each retrieval method is necessary to test whether evidence-coverage differences affect downstream answers; retrieval recall alone cannot establish answer quality.

## Evaluation measures

Supporting-fact recall is computed per question as the number of labeled supporting sentences completely covered by retrieved chunks divided by the number of distinct labeled supporting sentences. Token fragments may jointly cover a sentence, but fragments from different document variants cannot complete one another. The reported mean averages question-level recalls.

This corrects an earlier metadata limitation: a single fragment of a long sentence could previously receive credit for the entire supporting fact. Historical files lack the new token-span metadata and retain their legacy interpretation. Their recall figures should not be treated as measurements of the corrected criterion.

Retrieved tokens sum the BGE tokenizer counts attached to chunks. This excludes chat formatting, titles, the question, and generated output; it also need not equal Qwen's token count. It is a measure of retrieved context size, not an invoice estimate.

Answer exact match compares normalized strings after lowercasing, removing punctuation and articles, and collapsing whitespace. Token-F1 measures normalized token overlap. These local metrics can penalize a correct answer embedded in an explanatory sentence and do not implement every special case of the official HotpotQA scorer. They are reported as normalized answer metrics rather than official benchmark scores.

Retrieval latency measures query embedding and index search, including candidate-index probing for routers. Generation latency measures answer generation separately. Index construction and model loading are separate setup costs. Hardware, method order, warmup, and timing repetitions affect latency and must be recorded with the results.

## Historical development results

The committed development pilot evaluated 50 training questions with seed 14. Its 492 pooled documents produced identical contents for the 512- and 1024-token indexes because no document exceeded the smaller limit. The following results preserve the original measurement definition and are not corrected held-out results.

| Method | Legacy supporting-fact recall@5 | Mean retrieved tokens |
|---|---:|---:|
| Fixed 256 | 0.925 | 595.20 |
| Fixed 512 | 0.925 | 626.46 |
| Fixed 1024 | 0.925 | 626.46 |
| Adaptive | 0.925 | 595.06 |
| Semantic | 0.780 | 166.76 |

The router selected 256 tokens for 49 questions and 512 tokens for one. Its mean context reduction relative to fixed 256 was 0.14 tokens, approximately 0.024%, with unchanged measured recall. This is insufficient evidence of a useful adaptive advantage. Semantic chunking returned much less context but covered fewer supporting facts. [Retrieval summary](../results/adaptive_experiment/retrieval_summary.csv), [question-level results](../results/adaptive_experiment/retrieval_results.csv).

A separate adaptive-only generation pilot on the same 50 development questions recorded normalized exact match of 0.280 and token-F1 of 0.426. These measurements establish generation functionality but do not compare answer quality across retrieval methods. [Generation results](../results/adaptive_generation_50/generation_results.csv).

## Held-out retrieval results

The controlled run sampled 200 validation questions and used 50 disjoint
training questions for calibration. Calibration selected \(\lambda=0.001\): all
four candidate weights had the same mean recall (0.8583), while 0.001 had the
lowest mean retrieved-token count. The held-out retrieval results were:

| Configuration | Supporting-fact recall@5 | Mean retrieved tokens | Mean retrieval latency (ms) |
|---|---:|---:|---:|
| Fixed 256 | 0.9133 | 592.93 | 94.76 |
| Fixed 512 | 0.9133 | 617.39 | 96.00 |
| Fixed 1024 | 0.9133 | 617.96 | 94.70 |
| Adaptive, \(\lambda=0.001\) | 0.9133 | 592.19 | 95.58 |
| Similarity-only adaptive | 0.9133 | 595.47 | 95.97 |
| Semantic | 0.7118 | 166.56 | 97.38 |

All fixed and adaptive configurations achieved the same measured recall. The
cost-aware router used 0.74 fewer retrieved tokens than fixed 256, a reduction
of 0.125%, and 3.28 fewer than similarity-only routing, a reduction of 0.551%.
Its mean retrieval latency was 0.82 ms higher than fixed 256. These differences
show that the penalty influenced routing, but the context reduction relative to
the strongest fixed baseline was negligible. Semantic chunking reduced context
substantially at the cost of a 0.2015 absolute recall decrease. [Run
manifest](../results/heldout_comparison_200/run_manifest.json), [calibration
summary](../results/heldout_comparison_200/calibration_summary.csv), [retrieval
summary](../results/heldout_comparison_200/retrieval_summary.csv).

### Held-out generation results

Generation was evaluated on the first 25 questions in the held-out sample,
producing 150 answers across the six configurations. The shortened cohort was
chosen to keep the CPU-only experiment tractable; it is adequate for a pipeline
comparison but too small to support fine-grained significance claims.

| Configuration | Exact match | Token-F1 | Mean prompt tokens | Mean generation latency (ms) |
|---|---:|---:|---:|---:|
| Fixed 256 | 0.20 | 0.3054 | 715.28 | 24,678 |
| Fixed 512 | 0.16 | 0.2677 | 730.44 | 30,802 |
| Fixed 1024 | 0.16 | 0.2681 | 734.56 | 32,975 |
| Adaptive, \(\lambda=0.001\) | 0.20 | 0.3054 | 715.28 | 27,001 |
| Similarity-only adaptive | 0.20 | 0.3054 | 715.28 | 30,369 |
| Semantic | 0.36 | 0.4237 | 280.00 | 13,154 |

The fixed-256 and both adaptive configurations produced the same aggregate
answer scores and mean prompt length on this cohort, providing no downstream
quality advantage for routing. Semantic retrieval had lower evidence recall on
the full retrieval set but achieved the strongest lexical answer scores and the
shortest prompts on these 25 questions. This result may reflect removal of
distracting context, cohort variance, or metric sensitivity; it should be
treated as a promising observation rather than a general conclusion. [Generation
summary](../results/heldout_comparison_200/generation_summary.csv), [question-level
generation results](../results/heldout_comparison_200/generation_results.csv).

## Limitations

The sampled, pooled distractor corpus is substantially smaller and more constrained than full-Wikipedia retrieval. Even a held-out question sample does not establish performance on unseen domains or an independently assembled corpus. Short source passages may also make large candidate limits indistinguishable; corpus size alone does not guarantee greater granularity diversity.

The routing objective relies on one similarity score and a token penalty. It does not predict multihop evidence sufficiency or answer correctness. Searching every candidate index trades computational work for a potentially smaller generation context. Token savings must therefore be considered alongside recall and answer quality, without assuming latency or monetary savings.

The generation model is small, its prompt is fixed, and lexical answer metrics are sensitive to verbosity. A limited generation sample cannot establish small differences reliably. Repeated local timings characterize this implementation and machine, not a deployment service-level guarantee.

## Conclusion

The project provides an inspectable RAG experiment with fixed and semantic segmentation, two routing variants, grounded generation, and sentence-level evidence evaluation. The held-out retrieval experiment found equal evidence recall for the fixed and adaptive configurations, but only a 0.125% context reduction for cost-aware routing relative to fixed 256. The 25-question generation comparison likewise found no answer-quality improvement from routing. Together, these results do not support a practically meaningful adaptive advantage under the tested corpus and candidate sizes. Semantic chunking produced a real context reduction and stronger generation scores on the smaller generation cohort, but did not preserve supporting-fact recall across the full retrieval set. Equivalent or worse adaptive performance is a valid result and should not be recast as a successful optimization.

## References

1. Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W., Salakhutdinov, R., and Manning, C. D. (2018). [HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://aclanthology.org/D18-1259/). EMNLP, 2369–2380.
2. Zhong, Z., Liu, H., Cui, X., Zhang, X., and Qin, Z. (2025). [Mix-of-Granularity: Optimize the Chunking Granularity for Retrieval-Augmented Generation](https://aclanthology.org/2025.coling-main.384/). COLING, 5756–5774.
3. Zhang, X., Goswami, K., Oymak, S., Chen, J., and Lipka, N. [SmartChunk Retrieval: Query-Aware Chunk Compression with Planning for Efficient Document RAG](https://arxiv.org/abs/2602.22225). arXiv:2602.22225.
4. De Moura Júnior, P. R., Lelong, J., and Blangero, A. (2026). [Adaptive Chunking: Optimizing Chunking-Method Selection for RAG](https://aclanthology.org/2026.lrec-1.903/). LREC, 11535–11551.
