# SwiftHead V8 — Humming compact epilogue experiment

Apply this additive overlay after `v8_mma_compile_fix`. No production routing, SPEC_TOKENS, existing selector or old ablation is modified. This is an experimental real fused Humming **shared-memory to global-memory writer** (not a separate Top-K over dense logits, and not sharded GEMM). Humming mainloop, MMA tiling, quantization, scaling and intra-CTA reduction remain unchanged. SM89, FP16 C, dense GEMM, single projection part (`wide/fp8`, integer SwiftHead bits 1/2/3), N divisible by local width, no Stream-K/TMA only.

Source basis: upstream vllm-project/humming `humming/include/humming/epilogue/gmem_writer.cuh` blob `5727ed18daaa4f6d71e49285258aebbd57d1bc9d`, `humming/csrc/launcher/tensor.h` blob `b796a2dd3123f0e8cdc2b783ac2c0ffe05454036`, `humming/ops/utils.py`, `humming/layer.py`, `humming/tune/__init__.py`. The installed version is not assumed identical; structural anchors are checked and a mismatch stops the experiment. Source is copied from the locally installed package, not downloaded or overwritten. Source under upstream Apache-2.0 terms; copy retains package contents.

## Implementation

* Legacy writer's existing int4 shared-memory swizzle is reused. One 4/8-lane subgroup covers 32/64 columns of one row. Each lane reads eight final FP16 scores. Group shuffle reductions select 1/2/4 scores before any global output store. Intra-CTA K warp reduction stays intact; inter-CTA Stream-K is deliberately disabled to avoid selecting partial sums.
* Each candidate uses one signed INT32 key: high 16 bits contain signed-sortable FP16 score rank (negative values ordered correctly, signed zero canonicalized), low 16 bits contain reverse local offset. Tile index is implicit from output position. No global INT32 token ID is written per intermediate candidate. PyTorch INT32 topk merges compact keys; final global IDs feed existing FP16 refinement. Global ties need not agree with dense topk, local ties use lower local ID.
* By default the launcher in the isolated source copy has its output shape check changed from dense `[M,N]` to opaque FP16 `[M,2*(N/width)*local]`; the Python worker views this as compact INT32 `[M,(N/width)*local]`. All other standard tensor checks remain. `--dense-abi` keeps the original launcher and dense allocation, but still writes/reads only the compact prefix. The latter is useful to separate kernel from launcher issues, **not** a compact-allocation result.
* Each variant runs in a fresh subprocess with its own package copy and Humming JIT cache. Precompiled launcher is disabled for compact ABI so the modified shape checker is compiled. Original environment/package/caches remain unchanged for compact workers. Dense controls use the original package. Do not add the experimental package directory to vLLM's global PYTHONPATH or use it for model layers.

## Run

From the existing environment, with `swifthead` installed or importable:

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
python3 -m swifthead.humming_epilogue
python3 -m swifthead.benchmarks.profile_humming_epilogue \
  --model "$MODEL" --bits 2 --candidates 128 --m 1 16 64 \
  --width 32 --local 2 --mode graph --out results/v8_humming_epi_smoke
python3 scripts/report_selector.py results/v8_humming_epi_smoke --all
```

If the writer anchors match but launcher shape-check source is incompatible, try the read-only `python3 -m swifthead.humming_epilogue --dense-abi`, then use `--dense-abi` and a new result directory. This mode keeps original allocation. If writer anchors do not match, do not manually remove the checks: provide the installed source/version so the patch can be adapted.

Full sweep after smoke succeeds:

```bash
python3 -m swifthead.benchmarks.profile_humming_epilogue \
  --model "$MODEL" --bits 2 --candidates 128 \
  --m 1 16 32 64 128 256 512 1024 \
  --width 32 64 --local 1 2 4 --mode graph \
  --out results/v8_humming_epi_target
export DRAFT_MODEL=RedHatAI/Qwen3-8B-speculator.eagle3
python3 -m swifthead.benchmarks.profile_humming_epilogue \
  --model "$DRAFT_MODEL" --bits 2 --candidates 128 \
  --m 1 16 32 64 128 256 512 1024 \
  --width 32 64 --local 1 2 4 --mode graph \
  --out results/v8_humming_epi_draft
python3 scripts/report_selector.py results/v8_humming_epi_target results/v8_humming_epi_draft --all
```

`--hidden` accepts a real FP16 hidden capture; otherwise random normal seeded rows. Each geometry starts a fresh worker and refits weights. SHA256 confirms identical packed weights/scales/beta/indices and inputs across processes. No hard batch upper limit is added. K must fit candidate slots.

## Measurement / audit

* `humming-default`: native heuristic Humming configuration plus Radix/Individual selectors. `humming-matched`: explicit same non-Stream-K, non-TMA Humming configuration as compact. `humming-compact`: real fused writer and INT32 merge. Compare compact to matched to isolate the writer, then to default to assess practical gain. Refiner and inputs held fixed. `coarse_us` includes activation preprocessing and GEMM (with fused local select when applicable); `coarse_select_us` includes final merge; `head_us` includes FP16 refinement; `native_us` is dense FP16 linear. All Graph timings via existing `graph_us`.
* For every M and geometry, baseline dense non-Stream-K scores for x and -x are converted into sorted local keys, hashed in chunks. Compact worker poisons its buffer before execution and verifies SHA256 against both references before benchmarking. This is an implementation audit against the *same quantized GEMM*, not a requirement of native full-vocab top-k recall. A mismatch stops only that variant. Dense-ABI mode additionally checks unwritten tail. Changed-input graph candidate audit, Native Top1/Recall20/Recall100, greedy match and global overlap are separately reported. SHA hashes do not prove universal correctness. No task quality threshold is used to select algorithms.
* `coarse_intermediate_bytes` is logical writer output bytes, not measured DRAM traffic. `output_allocation_bytes` is the actual output tensor allocation, not total peak memory. All candidate tensors and merge/refinement workspace are extra.
* Parent `profile.csv` includes completed variant rows; per-worker CSV and error traces remain if a variant fails. `manifest.json` reports failures. Distinct result directory required. JIT compilation may take substantial time; no asynchronous work is promised. Source copies and caches retained under result directory.

## Limitations

No local GPU or Humming install available in authoring environment, so source patch anchors were checked against fetched upstream source, CPU reference/patch tests and project regression executed, but CUDA compilation and kernel numerical correctness must be verified by smoke audit. No live vLLM integration, Humming tuning sweep, persistent tuning cache, Stream-K final reduction, multi-part mixed-bit fusion, TMA, other GPU architectures or probabilistic sampler changes in this overlay. The explicit non-Stream-K control can be slower than default heuristics. Initial 32/64 width and L1/2/4 are chosen based on earlier measured candidate dispersion, not assumed optimal for other models. Keep existing paths unchanged until measured.
