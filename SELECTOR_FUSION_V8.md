# Selector tuning and coarse-selection fusion (v8)

Apply over `v8_eagle3_overlay` from the parent of `swifthead/`. No prior research
routes are removed; speculative token count and model scheduling are unchanged.

## Live selectors

`auto` retains the old device/graph heuristic. `tune` benchmarks PyTorch
`individual` and the existing FP16 `radix` selector on the selected coarse
backend for each physical M (plus FlashInfer `flash` in eligible eager mode).
`tune-local` additionally explores hierarchical local caps. These selectors
still consume the dense coarse logits. The final K, not local K, is the
number of original FP16 rows refined. Startup measures the whole compact
head (and argmax for greedy Draft) and records candidate recall and refined
winner match on the first <=16 rows of two synthetic probes; no bit equality
or quality threshold is imposed on selector tuning. Invalid IDs, duplicate
IDs and nonfinite values are rejected. Local caps are approximate and can
reduce quality, especially on clustered/nonuniform real data. A 2% switch
margin vs the baseline avoids switching for small differences. Coarse backend
and refiner selection are sequential; the old coarse qualification policy is
unchanged. Shape decisions are process-local, not persistent disk cache.
Unknown shapes use `individual` for `tune`/`tune-local`, not live tuning within
CUDA Graph capture. Explicit local selectors fail on insufficient candidate
slots, never silently reduce final K.

Graph FlashInfer is explicit: test `flashgraph` separately first. It requires
an installed `flashinfer.top_k` exposing `dsa_graph_safe`; this option alone
is not proof of compatibility with the actual CUDA/FlashInfer build. After
qualifying it for target and draft shapes, `SWIFTHEAD_FLASH_GRAPH=1` opts it
into `tune` / `tune-local` with graphs. No retry after CUDA failure. Old
FlashInfer `flash` remains eager-only in the evaluator. Same-path graph
qualification in the live runtime remains unchanged (not native exactness).

## Experimental fusion (head-only; not selected automatically yet)

- `mma-fused`: existing native packed 1/2/3-bit MMA arithmetic, with the
  output epilogue replaced by a 4-lane subgroup local selection. Each warp
  owns 8/16/32 vocabulary entries per output row. Round scores to FP16 before
  local comparison, keep 1/2/4/etc. scores and global IDs per local tile, then
  globally merge them. No dense [M,V] output allocated. It is **not Humming**.
  Warp selection and extra registers may outweigh I/O savings. The original
  MMA kernels remain untouched. Single unrotated contiguous vocabulary group;
  four-warps launch, existing activation packing, SM80+. Tail padded slots
  use -inf/-1. Assumes finite coarse scores (as existing radix path does).
- `humming-shard`: native Humming wide FP8 GEMM with vocabulary-sharded
  transformed weights, reusing the same converted activation. Select each
  dense shard immediately and merge. Does not materialize full [M,V] at once.
  Not a fused Humming kernel; still writes/reads each shard's dense logits.
  Measures launch overhead and the effect of smaller GEMMs and local caps.
  N and shard widths must be aligned to 128; uses existing projection
  repacking checks, with one transformed sharded set at a time.

Neither experimental coarse fusion path is integrated into the live dispatcher
or automatically selected. Do not interpret `humming-shard` as reduced total
DRAM traffic. `coarse_intermediate_bytes` is a logical output/working-set
estimate (does not include all temporaries, allocations or cache traffic).
`coarse_select_us`, `head_us`, `greedy_us` include all operations of the
respective route, with independently timed sub-stages. A fixed refiner is
used within a run. Use real hidden-state tensors via `--hidden` for meaningful
quality checks; default probes are synthetic. `global_overlap` compares IDs to
that family's dense global Top-K; native quality is separately measured with
FP16 linear, using local EAGLE3 IDs when benchmarking its reduced vocabulary.
`graph_set_overlap` checks changed-input replay, with ties potentially changing
IDs. E2E task accuracy/sampling quality still require a separate benchmark.

## Quick commands (from the parent of swifthead/)

```
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export DRAFT_MODEL=RedHatAI/Qwen3-8B-speculator.eagle3
python3 -m swifthead.benchmarks.profile_selector --model "$MODEL" \
  --bits 2 --candidates 128 --m 1 16 64 128 256 512 1024 \
  --families dense --coarse humming --mode graph --out results/v8_selector_target
python3 -m swifthead.benchmarks.profile_selector --model "$DRAFT_MODEL" \
  --bits 2 --candidates 128 --m 1 16 64 128 256 512 1024 \
  --families dense --coarse humming --mode graph --out results/v8_selector_draft
python3 scripts/report_selector.py results/v8_selector_target results/v8_selector_draft --all
```

For Fusion experiments run `--families mma-fused` or `--families humming-shard`
with a new output directory. `--mma-nw 4 --mma-rp 1 2 4 --mma-local 1 2 4` is
an initial bounded sweep. `--shard-width 8192 16384 32768 --shard-local 32 64 128`
is the corresponding Humming experiment. Use `--mode eager --selectors
individual radix flash` or separately `--mode graph --selectors flashgraph`
for installed FlashInfer comparisons. `--skip-graph-audit` is timing-only.
The reduced-vocabulary EAGLE3 loader is new and expects an explicit
`lm_head.weight` and `draft_vocab_size` / `transformer_layer_config.hidden_size`.

CPU validation is available without CUDA; CUDA compilation and Humming shard
performance require actual hardware. No measured speedup is claimed here.
