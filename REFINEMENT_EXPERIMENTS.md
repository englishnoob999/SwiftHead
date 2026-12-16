# v8 refinement experiments (overlay on worker_cleanup)

The default standalone draft bit width is now 2.0 (`DRAFT_BITS=1` retains
previous experiments). Target defaults, candidate budgets, graph shape policy,
Humming/packed routing and prior ablations remain intact. Default live refiner
remains `warp4`. `REFINER` selects target, `DRAFT_REFINER` selects draft in
`bench_speculative.sh`; the direct evaluator's `--draft-refiner` defaults to
inheriting `--refiner` for backward compatibility. No automatic selection of
new refinement kernels is enabled yet. Explicit experimental choices may be
slower and should be profiled first. Tensor Core FP32 accumulation is not
promised bit-identical to warp4 or dense Native; the warp reuse methods retain
the same two FP32 FMA accumulators and warp reduction order as warp4.

## Methods

- warp4/warp8/tiled/individual: original controls.
- sorted4/sorted8: flatten (hidden row, candidate ID) pairs, GPU sort by ID,
  one dot per warp (4 or 8 warps/CTA). Scatter to original candidate order.
- reuse4/reuse8/reuse16: same sort, fixed groups of 4/8/16 sorted jobs per
  warp; read each token's FP16 weight once per contiguous run, update each
  associated hidden row's own accumulator. A run crossing a fixed group
  boundary is split. No dynamic GPU->CPU synchronization or unique allocation.
- tc16raw: unsorted 16x16 pair tile, FP16 Tensor Core / FP32 accumulator;
  keep only the diagonal. Tests arithmetic benefits without the sorting cost.
- tc16/tc16k128/tc32: sorted pair tiles; BK=64/128/64. This is a diagnostic
  path: cross terms are deliberately computed then discarded, and repeated
  weights are not explicitly deduplicated.
- union16/union32: per 16/32 hidden rows, form a sorted union of candidates
  using static capacity and prefix ranks; a GPU kernel writes only distinct
  IDs. Tensor Core GEMM calculates those rows against distinct weight rows;
  another kernel gathers only requested pairs. Unused capacity tiles exit
  on device. Extra unrequested row/ID cross products are possible, but never
  the full vocabulary matrix. Temporary output capacity is ~2*ceil(M/R)*R*R*C
  bytes, plus sort/rank buffers. All allocations and launch sizes are fixed
  for given M/C; IDs and counts may change each replay.

## Quick isolated profile

```
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
python3 -m swifthead.benchmarks.profile_refinement --model "$MODEL" \
  --bits 2 --candidates 512 --coarse humming --m 1 16 32 64 128 256 512 1024 \
  --mode graph --full --out results/v8_refine_target
python3 scripts/report_refinement.py results/v8_refine_target
```

All methods use identical candidate IDs for isolated refinement measurement.
`prepare_us` includes GPU sort and, for union paths, rank/unique construction;
`kernel_us` uses precomputed jobs for diagnosis only. `refine_us` includes
preparation; `head_us` (with `--full`) measures actual coarse + selector +
refinement; stage times are independently measured and do not necessarily add.
`--coarse packed` avoids Humming. `--hidden PATH` accepts a saved tensor or
`{'hidden': tensor}` with enough real rows. Synthetic normal activations are
not task accuracy; `--ids-mode shared` deliberately maximizes reuse and is not
representative (incompatible with `--full`). `candidate_reuse`,
`logical_reuse_p*` and `union_reuse_r*` are logical job/load counts, not
measured DRAM bytes. `bit_exact` compares FP16 bits to warp4, not Native
cuBLAS; also report greedy/top20 agreement, absolute logit error vs warp4
and dense candidate logits. Unless `--skip-graph-check`, changed-data graph
replay checks both hidden states and candidate IDs against eager output.

GPU tests require CUDA/PyTorch with Triton and an appropriate CUDA toolkit;
new warp kernels build with the existing extension loader, Tensor Core
kernels JIT on first use. CPU tests exercise ordering, padding, duplicates,
union ranks, CLI and existing regression suite. GPU compile/qualification
has not been run in the authoring environment. New methods are experimental.
