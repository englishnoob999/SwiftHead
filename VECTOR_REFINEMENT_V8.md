# SwiftHead v8 vector refinement

Apply over `swifthead_v8_unified_geometry_memory_fix_overlay`, from the parent of `swifthead/`. No existing research modes removed. No changes to SPEC_TOKENS, candidate budget, KV allocation or batch limit.

## New variants

All compute the selected FP16 weight/hidden dot products with FP32 accumulation and return FP16 in original candidate order. The accumulation order differs from warp4; bit equality is diagnostic only. 16-byte aligned contiguous inputs/weights, hidden size divisible by 8, SM70+ required for vector CUDA paths.

- `vraw8/16/32`: one job per subgroup, no sorting.
- `vsort8/16/32`, `vsort16w8`, `vsort32w8`: sort by token ID to improve locality, one job per subgroup.
- `vreuse16x2`, `vreuse16x4`, `vreuse32x2`, `vreuse32x4`: fixed chunks of 2 or 4 jobs; identical token runs share 128-bit weight loads. Different IDs in a chunk execute sequentially.
- `vhead16x4`, `vhead32x4`, `vhead32x8`: one subgroup per possible job. Only the first job of an equal-token run within a fixed chunk executes, sharing its vector loads with the remaining jobs in the run. Different IDs can execute in parallel. Fixed launch geometry, no dynamic host count read. Inactive subgroups and register pressure are possible costs.

No persistent weight copy. Logical weight reuse does not imply equal DRAM reduction. CUDA compilation and real GPU performance have not been tested in the build environment.

## Target / draft microbenchmark

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export DRAFT_MODEL=RedHatAI/Qwen3-8B-speculator.eagle3
METHODS='warp4 warp8 tiled sorted4 sorted8 reuse4 tc16k128 tc32 vraw8 vraw16 vraw32 vsort8 vsort16 vsort32 vsort16w8 vsort32w8 vreuse16x2 vreuse16x4 vreuse32x2 vreuse32x4 vhead16x4 vhead32x4 vhead32x8'
python3 -m swifthead.benchmarks.profile_refinement --model "$MODEL" --bits 2 --candidates 128 --m 1 16 32 64 128 256 512 1024 --ids-mode compact --width 64 --local 1 --methods $METHODS --mode graph --out results/v8_vector_target
python3 scripts/report_refinement.py results/v8_vector_target
```

`--ids-mode compact` uses the dense reference of the Humming compact epilogue with matched no-Stream-K configuration. Only the refinement is timed; it is not an E2E compact benchmark. Use `--ids-mode coarse` for the original dense candidates or `--width 32 --local 2` for another compact geometry. EAGLE3 reduced vocabulary loader is supported. Synthetic hidden rows by default; `--hidden /path/to/hidden.pt` accepts real FP16 hidden rows (or dict with `hidden`). `--ids-mode shared` is artificial maximum-reuse stress. Sort time is included in `refine_us`. Graph audit changes hidden values and candidate ordering; reference-score and greedy/top20 diagnostics are separate from language accuracy. `--full` only supports `--ids-mode coarse`.

## Live integration

`SWIFTHEAD_VECTOR_REFINE=1` adds a shortlist to `REFINER=auto` and `DRAFT_REFINER=auto`; `full` adds all 15, `0` preserves prior shortlist (default). Cache identity includes this policy and source hash. Old stagewise backend-then-refiner search remains; not exhaustive joint search. New paths are opt-in pending GPU qualification. No bit equality gate. Existing explicit refiners remain available.

```bash
export SWIFTHEAD_VECTOR_REFINE=1
export REFINER=auto DRAFT_REFINER=auto
export SWIFTHEAD_DETAIL_ROUTES=0
# Keep prior unified backend/EAGLE3 environment; SPEC_TOKENS unchanged.
SPEC_METHODS='stock swifthead-both' BATCHES='1 8 32 64 128 256' OUT=results/v8_vector_e2e bash scripts/bench_speculative.sh
```

For TP1 diagnostics only, `SWIFTHEAD_DETAIL_ROUTES=1` records actual backend/geometry/refiner row counts in `routes.json`. Draft graph counters allocated before capture; one extra device counter update per accelerated graph draft sampling call, so do not use this run for performance conclusions. Target counts are logical active rows, draft graph counts physical rows including padding. `python3 scripts/report_refiner_routes.py results/...` prints actual counts and tuned shape/config tables separately. This does not measure geometry-specific task accuracy or acceptance.
