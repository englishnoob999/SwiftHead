# SwiftHead

SwiftHead accelerates the language-model output head with a low-bit projection, candidate selection, and FP16 rescoring. It plugs into `vllm serve` for greedy decoding, with separate acceleration for the target and EAGLE3 draft heads. The target head searches a shortlist, so it can change the generated tokens.

## GSM8K full-test results

On all **1,319 GSM8K test questions**, SwiftHead increased output throughput by **20.32%** at **batch size 16**, with nearly the same answer accuracy. Both runs used standard KV caching during generation. Cross-request prefix caching was disabled in both runs.

| Metric | Stock vLLM | SwiftHead |
| --- | ---: | ---: |
| GSM8K answer accuracy | 84.38% | 84.61% |
| Output throughput | 992.01 tok/s | **1,193.62 tok/s** |

This was one reported TP1 greedy evaluation with 1.25-bit SwiftHead and 256 candidates. [Measurement details](docs/technical-report.md#42-gsm8k-accuracy-and-generated-sequence-agreement)

## Install and serve

Use a Linux CUDA environment with **vLLM 0.34.0**, its matching PyTorch and Triton, and a CUDA development toolkit for kernel JIT builds. The default Unified preset requires a compatible Humming installation. The serving integration targets untied FP16 Qwen3 output heads and local TP1/TP2. See the [serving guide](docs/vllm-plugin.md) for Docker Compose, cached model snapshots, and the tested model pair.

From the repository root, install SwiftHead into the vLLM environment and start the server. Set `MODEL` to a supported model ID or cached snapshot path.

```bash
python -m pip install --no-build-isolation -e .
USE_SWIFTHEAD=1 vllm serve "$MODEL" --dtype half \
  --max-model-len 4096 --served-model-name swifthead
```

The serving defaults are 1.25-bit for the target and 2-bit for the EAGLE3 draft, with 128 candidates per rank. To use Packed in an environment without Humming, set `SWIFTHEAD_COARSE_BACKEND=packed`. Set `USE_SWIFTHEAD=0` for the stock baseline. For TP2 or EAGLE3, use the matched ON/OFF [benchmark commands](docs/benchmarking.md).

## Serving performance

The reported serving runs below used earlier 2-bit target presets. The new 1.25-bit target default has no corresponding HTTP serving result in this table.

Reported `vllm serve` runs used 1,024 input and 1,024 output tokens per request. Each row compares SwiftHead ON and OFF within the same TP and decode mode. Both sides of the EAGLE3 comparison used EAGLE3. This table selects three concurrency levels from C=1, 2, 4, 8, 16, and 32. Values are aggregate output tokens per second from one reported run per setting.

| Serving mode | C=1 off → on | C=8 off → on | C=32 off → on |
| --- | ---: | ---: | ---: |
| TP1 autoregressive, earlier serving preset | 130.97 → 157.04 (+19.91%) | 795.94 → 898.66 (+12.91%) | 1,726.99 → 1,809.38 (+4.77%) |
| TP2 autoregressive, Unified follow-up | 199.78 → 229.68 (+14.97%) | 1,210.24 → 1,348.64 (+11.44%) | 2,418.86 → 2,635.01 (+8.94%) |
| TP2 EAGLE3, target and draft | 292.27 → 330.24 (+12.99%) | 1,477.51 → 1,649.80 (+11.66%) | 2,340.70 → 2,542.92 (+8.64%) |

For TP2 EAGLE3, TPOT P95 fell by 7.19–12.09% across the six concurrency levels. Each of these ON/OFF runs completed all 504 requests. The TP2 autoregressive follow-up uses the OFF values from the earlier run. Prompt traces, complete launch logs, and hardware metadata for the HTTP measurements were unavailable for this summary. [Results and CSVs](docs/vllm-plugin.md#server-measurements)

The older L40S in-process EAGLE3 benchmark used shorter prompts and 128 output tokens. It measured +1.49–23.89% for TP1 and +12.64–17.26% for TP2. The report gives both protocols, the Humming epilogue microbenchmarks, and the limits of the available quality evidence. [Technical report](docs/technical-report.md)

## Output quality

### Top-100 candidate retrieval by bit width

The offline sweep used **512 candidates** on **2,048 held-out decode rows**. Recall@100 is the average share of the dense FP16 head's top 100 recovered. Full-100 is the share of rows that retained all 100.

| Bits | Recall@100 (uniform) | Full-100 (uniform) | Recall@100 (RMSNorm) | Full-100 (RMSNorm) |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 94.20% | 9.72% | 94.34% | 9.72% |
| 1.125 | 96.19% | 16.80% | 98.42% | 45.26% |
| **1.25** | **96.95%** | **24.02%** | **98.84%** | **58.50%** |
| 1.5 | 98.06% | 41.06% | 99.29% | 77.49% |
| 2.0 | 99.61% | 93.85% | 99.66% | 94.63% |
| 3.0 | 99.84% | 99.07% | 99.93% | 99.12% |

Every configuration shown matched the dense head's top-1 token on all 2,048 fixed input rows after FP16 rescoring. [Full candidate-budget sweep](docs/data/archived-top100-recall.csv)

### GSM8K accuracy by batch size

This earlier evaluation used a **128-question subset** of the GSM8K test set, TP1 greedy decoding, and **1.25-bit SwiftHead with 256 candidates**.

| Batch size | Stock accuracy | SwiftHead accuracy |
| ---: | ---: | ---: |
| 1 | 87.50% | 87.50% |
| 2 | 86.72% | 87.50% |
| 4 | 87.50% | 87.50% |
| 8 | 86.72% | 87.50% |
| 16 | 87.50% | 87.50% |

[Subset accuracy and counts](docs/data/archived-gsm8k.csv) · [Full-test result](#gsm8k-full-test-results)

## Project documentation

- [Serving and configuration](docs/vllm-plugin.md)
- [Benchmark commands and measurement protocol](docs/benchmarking.md)
- [Technical report](docs/technical-report.md)
- [Source provenance and dependencies](PROVENANCE.md)
