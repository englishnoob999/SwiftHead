# Persistent SwiftHead throughput benchmark (v8)

Apply this overlay after v8 quick_bench (including padding guard and unbounded batch). Run from the existing project layout, with the editable package already installed as before.

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export DRAFT_MODEL=Qwen/Qwen3-0.6B
QUICK=1 PERSISTENT=1 TARGET_HEAD_GRAPH=1 \
OUT=results/v8_persistent_smoke BATCHES="1 8 32" MAX_TOKENS=64 \
TARGET_BITS=2 TARGET_CANDIDATES=512 DRAFT_BITS=1 DRAFT_CANDIDATES=128 \
SPEC_TOKENS=3 bash scripts/bench_speculative.sh
```

* Persistent mode loads once per method/bit configuration and reuses the engine across the requested batch sizes. `max_num_seqs` is the largest requested batch; individual measured batches use a prefix of the same seeded tasks. No accuracy scoring; fixed output length. Each batch has its own warmup and reset/delta of route/spec counters. Legacy per-batch and full accuracy modes remain available.
* vLLM V2 0.34.0 decode capture requests are powers of two plus the exact maximum; prefill/mixed capture token sizes are 128,256,512,1024 (vLLM may filter these). Draft kernel prewarm uses the representative request sizes. This is the requested size plan, not a claim about every capture vLLM actually makes.
* Independent target head graph captures powers-of-two **logit row counts** up to max batch times (1+spec tokens), not just requests. Coarse projection, selector, FP16 refinement (and compact greedy for non-spec TP1) are captured. Native speculative verifier, dense scatter and model graph remain outside this independent graph. The graph is built from synthetic inputs before measurement; replay is qualified against same-shape eager projection, not FP16 native or all possible unpadded inputs. Padded hidden rows are zeroed and outputs sliced before verification. Padding can change the approximate numerical path and execution cost.
* `TARGET_HEAD_GRAPH=0` uses eager target head with model graphs unchanged. `SELECTOR=auto` resolves to PyTorch for target local graph, not FlashInfer; explicit flash is rejected for this experimental path. `AUTOTUNE=0` default for QUICK; setting 1 tunes representative target buckets and is slower. TP1 only for target local graph experiment. Draft padding guard remains enabled.
* Graphs retain their own memory; no shared graph memory pool or arbitrary cross-graph replay aliasing. If memory runs out, reduce max batch or `GPU_MEMORY_UTILIZATION` to leave head graph space. GPU capacity and vLLM constraints still apply.
* Result paths: `OUT/spec/<method>/startup.json`, `OUT/spec/<method>/m<N>/summary.json`, and per-batch relative symlinks under `OUT/spec/m<N>/<method>/`. `scripts/report_speculative.py` handles both layouts. `TargetGraph` is real replay rows / accelerated target rows. `GraphPad` is padded rows / physical local graph rows. `DraftGraph` includes the existing physical draft graph row counters. No target/draft graph coverage is claimed when the corresponding route is not enabled. A requested target head graph with zero measured replay rows fails the run.
* Changing candidate count, bit width, or spec token count still requires a new run (no live switching). CPU tests and syntax checks only in the development environment; real vLLM/CUDA graph integration must be tested on the target GPU.
