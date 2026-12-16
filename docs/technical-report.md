# SwiftHead: Low-Bit Candidate Projection and Compact Refinement for LLM Inference

Technical report · 2026-12-16

## Abstract

SwiftHead accelerates the vocabulary projection in a language-model output head. It uses a weight-only low-bit projection to retrieve candidate tokens, then evaluates the candidate rows with the retained FP16 weights. A fused selection epilogue reduces the coarse projection's intermediate output, and an eligible tensor-parallel greedy path exchanges one score and token ID per rank and row. In reported vLLM HTTP serving runs with 1,024 input and 1,024 output tokens, SwiftHead increased TP2 EAGLE3 output throughput by **8.64–12.99%** over the EAGLE3 baseline at request concurrency 1–32. An earlier in-process L40S benchmark measured **12.64–17.26%** for TP2 EAGLE3 with 128 output tokens. In the target-head microbenchmark, Compact reduced latency from 4,968.0 to 3,792.1 µs at 1,024 head rows. SwiftHead is approximate. The evaluation distinguishes serving throughput, head latency, candidate retrieval quality, and task accuracy.

## 1. Scope and related work

Vocabulary projection maps each hidden vector to a score for every token. Its cost depends on the vocabulary size, hidden size, rows processed per step, and how the scores are selected or gathered across GPUs. SwiftHead fits a second, low-bit representation of the head at startup and reserves the stored FP16 rows for candidate rescoring. This approach is independent of the precision used for the transformer layers. vLLM supplies the serving engine, and EAGLE3 creates draft proposals that the target verifies. SwiftHead can replace the projection on either head. FlashHead also studies candidate retrieval for language-model heads and uses balanced clustering and multiprobe retrieval. [vLLM paper](https://arxiv.org/abs/2309.06180) · [EAGLE3 paper](https://arxiv.org/abs/2503.01840) · [FlashHead paper](https://arxiv.org/abs/2603.14591)

## 2. Method

### 2.1 Weight-only candidate projection

For vocabulary size $V$ and hidden size $K$, let $W\in\mathbb{R}^{V\times K}$ be the output matrix and $x\in\mathbb{R}^{K}$ an input hidden vector. For a partition $P$ of input channels, SwiftHead fits

$$
W_{:,P} \approx \operatorname{diag}(a_P)\,Q_P\,\operatorname{diag}(b_P).
$$

The positive scales $a_P$ and $b_P$ are per vocabulary row and per input channel, respectively. Each $Q_P$ entry is a signed odd level in $\{-(2^b-1),\ldots,-1,1,\ldots,2^b-1\}$ with step two. The default fit alternates scale updates and quantization under squared reconstruction error. Both scales are stored in FP16, and the final codes are computed using the rounded scales. Fractional 1.125-, 1.25-, and 1.5-bit configurations assign 12.5%, 25%, and 50% of input channels to a 2-bit partition and the rest to a 1-bit partition. The default ranking uses the squared residual of a binary fit. Each partition is fitted independently, and its coarse score contribution is added at inference. Integer 1-, 2-, and 3-bit presets are also available.

The default serving budget is 128 candidates per rank, with nominal 1.25-bit target and 2-bit draft projections. The reported HTTP serving runs used the earlier 2-bit target presets. Packed kernels use bit-plane storage. The measured Humming path uses a wide encoding with 3-bit storage for the nominal 2-bit representation and FP8 activations. Both configurations retain the original FP16 head for rescoring. The nominal bit width describes the quantizer levels, while resident memory includes FP16 weights, scales, and auxiliary layouts. [Quantization implementation](../quantization.py) · [Humming](https://github.com/vllm-project/humming)

### 2.2 Selection, rescoring, and CUDA Graphs

Dense coarse routes write one approximate score per vocabulary entry before selecting candidates. In the Compact Humming route, the epilogue keeps the top $L$ entries per tile of $T$ vocabulary positions. A 32-bit sortable key represents the FP16 score and local token ID. A second pass merges the retained tile entries. Tile-local truncation can remove a candidate that global top-$k$ selection would have kept. After selection, SwiftHead recomputes the candidate logits against the original FP16 weight rows and applies greedy selection on eligible serving requests.

For $M$ head rows and an aligned vocabulary, the coarse output is $2MV$ bytes for dense FP16 scores and $4M(V/T)L$ bytes for Compact keys. At $M=1024$, $V=151{,}936$, $T=64$, and $L=1$, these buffers are **296.75 MiB** and **9.27 MiB**. This calculation describes materialized output sizes. The measurements below time the head and do not instrument physical DRAM traffic.

Unified prewarms eligible shapes and measures Packed, Dense Humming, and Compact where available. It tunes the refiner on the selected route and caches decisions by device, weights, configuration, and software identity. The serving preset captures independent target-head CUDA Graphs for prepared row sizes. vLLM manages the model Graphs separately. Requests and batches outside the eligibility checks use the stock target sampler. [Serving configuration](vllm-plugin.md)

### 2.3 Tensor parallelism and EAGLE3

Each TP rank fits and evaluates its own vocabulary shard. The eligible greedy path reduces each local shortlist to a winner, then all-gathers one FP32 score/ID pair per rank and row. Scores tied across ranks use the smaller global token ID. The pair occupies 8 bytes per rank and row, with the vocabulary ID representable as an integer in FP32. A separate path gathers equal-width candidate lists in global token-ID space. Model-layer collectives remain part of vLLM execution. The measured TP2 gains include the combined effect of projection, selection, rescoring, verification, and the winner exchange. The measurements contain no dense-FP16 control using the same exchange.

EAGLE3 supplies multiple draft tokens for target verification. The target and draft can use different candidate selectors and refiners. In eligible greedy verification, SwiftHead can check the draft prefix using compact target winners. Approximating the target head changes the verifier's score inputs and can change the accepted sequence. Approximating the draft can also alter its proposals and acceptance rate. [TP candidate reduction](../benchmarks/live_candidates.py) · [Compact verification](../benchmarks/compact_verify.py)

## 3. End-to-end evaluation

### 3.1 HTTP serving with long inputs and outputs

The reported protocol used 1,024 input and 1,024 output tokens per request. Client concurrency $C$ was 1, 2, 4, 8, 16, and 32, with $8C$ requests per setting. Output throughput is aggregate generated tokens per second. TTFT is time to first token, and TPOT is time per output token. Each setting has one reported run. The submitted tables contain 504 successful requests per arm and no request errors. Complete launch logs, hardware metadata, input traces, and route histograms for these HTTP runs were unavailable. The row-level measurements are included as CSV.

| HTTP setting | C=1 stock → SwiftHead | C=8 stock → SwiftHead | C=32 stock → SwiftHead | Gain over all C |
| --- | ---: | ---: | ---: | ---: |
| TP1 autoregressive, earlier preset | 130.97 → 157.04 | 795.94 → 898.66 | 1,726.99 → 1,809.38 | +4.77–19.91% |
| TP2 autoregressive, Unified follow-up | 199.78 → 229.68 | 1,210.24 → 1,348.64 | 2,418.86 → 2,635.01 | +8.94–14.97% |
| TP2 EAGLE3, target and draft | 292.27 → 330.24 | 1,477.51 → 1,649.80 | 2,340.70 → 2,542.92 | +8.64–12.99% |

Throughput is in output tokens/s. TP2 Unified autoregressive ON was a follow-up that used the previously reported OFF values. The earlier TP2 autoregressive preset measured +7.41–14.57% over stock. The follow-up was 0.35–1.42% faster than the earlier ON run, without per-shape route selection logs. [TP1 table](data/serve-on-off-1024.csv) · [TP2 autoregressive table](data/serve-tp2-on-off-1024.csv) · [TP2 Unified follow-up](data/serve-tp2-unified-followup.csv)

| Client concurrency | EAGLE3 off/on tok/s | Gain | TPOT P95 off/on (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 292.27 / 330.24 | +12.99% | 3.58 / 3.17 |
| 2 | 505.51 / 566.66 | +12.10% | 3.92 / 3.50 |
| 4 | 924.66 / 1,023.28 | +10.67% | 4.45 / 4.13 |
| 8 | 1,477.51 / 1,649.80 | +11.66% | 5.79 / 5.09 |
| 16 | 1,951.84 / 2,135.39 | +9.40% | 8.78 / 7.99 |
| 32 | 2,340.70 / 2,542.92 | +8.64% | 14.60 / 13.48 |

In this table, off/on refers to SwiftHead. Both arms enable EAGLE3. At C=32 the separate SwiftHead autoregressive run reached 2,635.01 tok/s, while the SwiftHead EAGLE3 run reached 2,542.92 tok/s. This is a 3.49% difference across reported runs. The HTTP EAGLE3 log supplied throughput and latency without acceptance or route counts, so it does not identify the cause. [TP2 EAGLE3 table](data/serve-tp2-eagle3-on-off-1024.csv)

### 3.2 In-process EAGLE3 on L40S

The archived short-sequence benchmark used NVIDIA L40S GPUs, vLLM 0.34.0, the Qwen3-8B GPTQ INT4 target with an FP16 head, and the `RedHatAI/Qwen3-8B-speculator.eagle3` draft. Both arms used the same EAGLE3 checkpoint, greedy decoding, three speculative tokens, model CUDA Graphs, and 128 output tokens per request. SwiftHead used Unified with nominal 2-bit projections and 128 candidates per rank for both models, plus target-head Graphs. Each table entry is a fixed-size batch $B$. For example, at B=32 the TP2 prompt lengths ranged from 58 to 126 tokens with a median of 81. The HTTP runs use a different workload and measurement boundary.

| In-process batch | TP1 stock | TP1 SwiftHead | TP1 gain | TP2 stock | TP2 SwiftHead | TP2 gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 259.14 | 321.06 | +23.89% | 403.91 | 469.97 | +16.36% |
| 8 | 1,501.52 | 1,795.80 | +19.60% | 1,919.43 | 2,172.38 | +13.18% |
| 32 | 3,508.65 | 3,760.37 | +7.17% | 3,552.85 | 4,045.37 | +13.86% |
| 128 | 4,578.19 | 4,646.54 | +1.49% | 4,506.03 | 5,095.71 | +13.09% |
| 256 | 4,540.99 | 4,619.65 | +1.73% | 4,222.28 | 4,767.12 | +12.90% |

The full nine-point TP2 sweep gained 12.64–17.26%. At B=32 the draft acceptance rate was 51.78% for stock and 51.97% for SwiftHead. Acceptance measures how often proposals survive verification. [All 18 archived comparisons](data/archived-eagle3-throughput.csv)

## 4. Head microbenchmarks and quality

The following measurements time the target head under CUDA Graph replay with 128 candidates and a nominal 2-bit Humming projection. Each column selects the fastest recorded route in its family at the given head row count $M$.

| Head rows | Dense Humming (µs) | Compact Humming (µs) | Compact tile / local keep |
| ---: | ---: | ---: | ---: |
| 1 | 306.38 | 312.73 | 64 / 1 |
| 16 | 349.18 | 341.40 | 64 / 1 |
| 32 | 391.78 | 365.36 | 64 / 1 |
| 64 | 475.34 | 417.18 | 64 / 1 |
| 128 | 675.64 | 566.89 | 64 / 1 |
| 256 | 1,223.48 | 1,015.19 | 64 / 1 |
| 512 | 2,577.41 | 1,983.49 | 32 / 1 |
| 1,024 | 4,968.04 | 3,792.08 | 64 / 1 |

At M=1 Compact was about 2.1% slower in this Humming-only comparison. At M=1,024 it delivered 1.31× the dense head speed. In the comparison with Stream-K disabled for both routes, Dense took 4,965.79 µs and Compact 32/2 took 3,885.67 µs, a 21.75% reduction. This comparison includes projection, selection, and refinement. [Microbenchmark rows](data/humming-head-microbench.csv)

Candidate top-1 coverage is the fraction of rows for which the reference dense head's top token appears among the candidates. At M=1,024 the draft head's fastest dense route recorded 99.02% coverage. Compact 64/1 reached 94.24% and 64/2 reached 98.44%, at 1,023.59 and 1,051.03 µs respectively. These are retrieval measurements on benchmark rows. They inform the speed/coverage trade-off for the local keep count.

### 4.1 Held-out candidate recall

An earlier offline sweep compared the shortlisted IDs with the dense FP16 top 100 on 2,048 held-out decode rows from the same capture. Recall@100 is the mean fraction of those 100 IDs retained. Full-100 coverage is the fraction of rows retaining all 100 IDs. The table fixes the candidate budget at 512 and compares uniform importance with the RMSNorm-aware fit.

| Bits | Recall@100, uniform | Full-100, uniform | Recall@100, RMSNorm | Full-100, RMSNorm |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 94.2002% | 9.7168% | 94.3442% | 9.7168% |
| 1.125 | 96.1914% | 16.7969% | 98.4209% | 45.2637% |
| 1.25 | 96.9468% | 24.0234% | 98.8442% | 58.4961% |
| 1.5 | 98.0635% | 41.0645% | 99.2871% | 77.4902% |
| 2 | 99.6060% | 93.8477% | 99.6641% | 94.6289% |
| 3 | 99.8384% | 99.0723% | 99.9326% | 99.1211% |

After FP16 rescoring, the top-1 token matched the dense head on all 2,048 rows for the 512-candidate configurations shown. These are per-row comparisons on fixed hidden states under an earlier benchmark setup. The CSV includes candidate budgets from 128 to 2,048 and the post-rescore top-1 match rate. [Full recall sweep](data/archived-top100-recall.csv)

### 4.2 GSM8K accuracy and generated sequence agreement

The reported full-test follow-up used all 1,319 GSM8K test questions with TP1 greedy decoding, batch size 16, 1.25-bit SwiftHead, and 256 candidates. Stock scored 84.38% at 992.01 output tok/s. SwiftHead scored 84.61% at 1,193.62 output tok/s, a 0.23 percentage-point accuracy difference and a 20.32% throughput gain. The SwiftHead target path covered 99.94% of measured decode rows. The figures come from the reported evaluation summary.

The archived TP1 autoregressive run evaluated a **128-question subset of the GSM8K test set** at five batch sizes using greedy decode, 1.25-bit SwiftHead, and 256 candidates. Accuracy is the fraction of correct answers on that subset, scored by normalized answer match. The saved responses were also aligned by question ID to count exact matches of the complete output token-ID lists.

| Batch size | Stock accuracy | SwiftHead accuracy | Identical token sequences |
| ---: | ---: | ---: | ---: |
| 1 | 87.50% | 87.50% | 128/128 |
| 2 | 86.72% | 87.50% | 119/128 |
| 4 | 87.50% | 87.50% | 124/128 |
| 8 | 86.72% | 87.50% | 120/128 |
| 16 | 87.50% | 87.50% | 127/128 |

End-to-end task accuracy for the TP2 EAGLE3 serving configurations remains unevaluated. [Paired GSM8K counts](data/archived-gsm8k-paired.csv) · [Accuracy and unparsed counts](data/archived-gsm8k.csv)

## 5. Limits of the results

- Candidate omission and FP16 arithmetic can alter greedy output. The serving support described here targets greedy decode with untied FP16 Qwen3 output heads. The documented integration covers local TP1/TP2 and the compatible EAGLE3 configuration.
- The Compact epilogue was qualified on SM89 with compatible Humming kernels and supported geometry. Independent Graph capture and retention of the original FP16 output weights affect startup time and GPU memory.
- These measurements are a single-model study. Each reported HTTP condition has a single run. Serving gains vary with context length, scheduler behavior, concurrency, backend selection, and draft acceptance. The HTTP records lack enough metadata to estimate repeatability or attribute the long-sequence gain to a single component.
- The distribution and quality evidence is limited to the reported candidate coverage and archived GSM8K runs. The code includes research and comparison tools for additional workloads. The end-to-end comparisons in this report use matched stock vLLM controls.

The [benchmark guide](benchmarking.md) records checkpoint revisions, the public reproduction commands, and the fields to capture when repeating the measurements.
