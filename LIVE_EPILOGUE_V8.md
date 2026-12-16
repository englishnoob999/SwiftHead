# Experimental unified live Head backend

Apply over v8_humming_compact_epilogue. Existing modes and research benchmarks remain unchanged. New opt-in coarse backends: `unified` (packed, Humming dense, Compact Epilogue, and native FP16 argmax where legal), `compact` (only compact geometries for tuned shapes). Both are experimental. Native is FP16 linear + argmax (one score and ID per row), not the full stock vLLM sampling path. Native is limited to TP1 greedy; stochastic target uses shortlist paths. Compact is SM89, FP16, single projection, aligned vocabulary, non-Stream-K, no TMA. Unseen/unprepared shapes use existing packed fallback. Speculative settings are unchanged.

The worker launcher copies installed Humming into an isolated, content-addressed package before vLLM is imported. Normal and compact kernels coexist in a process; compact metadata is embedded in cubin and validated by the copied launcher. No stock installation is edited. Incompatible Humming sources fail closed. The first execution compiles a fresh launcher and kernels. Each compact shape is checked on two synthetic inputs against dense same-config local keys before use, including cache hits. This is not a guarantee of native output equivalence. GPU validation of this new live integration is pending; isolated compact benchmark has already run on the user's L40S.

The tuner times complete projection/selection/refinement (and greedy reduction where applicable), then optionally searches refiners on the winning route. It records synthetic candidate quality without a bit-equivalence veto. This is stagewise, not exhaustive joint search. Cache is per physical M, weight digest, device, configuration, code and Humming source. `SWIFTHEAD_ROUTE_CACHE_MODE=on|off|refresh`, `SWIFTHEAD_ROUTE_CACHE` (directory), `SWIFTHEAD_EPILOGUE_CACHE` (isolated source/JIT directory), `SWIFTHEAD_EPILOGUE_GEOMETRIES=32x2,64x2,32x1,64x1,32x4,64x4`. Cache stores decisions, not CUDA graphs. Start with two geometries to reduce startup cost. Existing coverage fields count plugin-handled rows including native; use `scripts/report_backend_routes.py` to distinguish them. No bit-exact guarantee for approximate routes.

## Smoke
```
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export SPEC_METHOD=eagle3 DRAFT_MODEL=RedHatAI/Qwen3-8B-speculator.eagle3
export QUICK=1 PERSISTENT=1 MODEL_GRAPH=1 TARGET_HEAD_GRAPH=1
export TARGET_BITS=2 TARGET_CANDIDATES=128 DRAFT_BITS=2 DRAFT_CANDIDATES=128
export TARGET_COARSE_BACKEND=unified DRAFT_COARSE_BACKEND=unified
export SELECTOR=tune DRAFT_SELECTOR=tune REFINER=auto DRAFT_REFINER=warp4 AUTOTUNE=0
export COMPACT_GREEDY=on SPEC_TOKENS=3 TEMPERATURE=0 MAX_TOKENS=128
export SWIFTHEAD_EPILOGUE_GEOMETRIES=32x2,64x2
SPEC_METHODS='stock swifthead-both' BATCHES='1 8 32' OUT=results/v8_unified_smoke bash scripts/bench_speculative.sh
python3 scripts/report_backend_routes.py results/v8_unified_smoke
```
For full geometry sweep unset `SWIFTHEAD_EPILOGUE_GEOMETRIES`; use a new OUT for each run. Set `TARGET_COARSE_BACKEND=compact` to explicitly test compact on tuned target shapes; keep `DRAFT_COARSE_BACKEND=auto` for isolated target ablation. Use `COMPACT_GREEDY=audit` in a separate diagnostic run. GPU integration untested in development environment; no E2E speedup claimed.
