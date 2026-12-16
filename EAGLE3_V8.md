# SwiftHead v8 EAGLE3 integration (experimental)

Apply this overlay after `v8_compact_greedy`. It preserves standalone draft,
all previous refiners and benchmark/ablation modes. `SPEC_METHOD=draft_model`
remains the backward-compatible default; use `SPEC_METHOD=eagle3` explicitly.

## Scope

vLLM 0.34.0 V2, TP1/PP1, FP16 Qwen3 target and plain FP16 EAGLE3 draft head,
standard rejection sampling, greedy draft proposals. The target may be GPTQ
as long as its lm_head satisfies the existing FP16 guard. The RedHat checkpoint
`RedHatAI/Qwen3-8B-speculator.eagle3` has a 32000-entry draft vocabulary and
is trained for `Qwen/Qwen3-8B` (not specifically for the GPTQ target).
Target hidden-state capture and EAGLE3 feature feedback stay in vLLM.

SwiftHead accelerates only draft projection/candidate selection/recomputation.
At load time validate `draft_id_to_target_id` (offsets, not absolute IDs); add
local IDs to offsets, verify uniqueness and bounds in target vocab. During
sampling, map the local winning token into target ID space once, avoiding a
full target-vocab logits allocation. Native fallback is not remapped. Invalid
local IDs are made -1 before lookup and caught on active rows; graph padding
uses the existing idx_mapping guard. For non-monotone mappings, a tie may
choose a different target ID from stock; SwiftHead is approximate. Native
`use_local_argmax_reduction` is disabled for EAGLE3 because the local head IDs
are not target IDs. Keep standard greedy Compact Target verification; audit
compares against native verifier on the same approximate target candidates.

## Run

Download checkpoints to the mounted HF cache (outside an offline worker):

```sh
hf download RedHatAI/Qwen3-8B-speculator.eagle3
```

Run inside the existing container:

```sh
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export SPEC_METHOD=eagle3
export DRAFT_MODEL=RedHatAI/Qwen3-8B-speculator.eagle3
export QUICK=1 PERSISTENT=1 MODEL_GRAPH=1 TARGET_HEAD_GRAPH=1
export TARGET_BITS=2 TARGET_CANDIDATES=128 DRAFT_BITS=2 DRAFT_CANDIDATES=128
export TARGET_COARSE_BACKEND=auto DRAFT_COARSE_BACKEND=auto
export REFINER=auto DRAFT_REFINER=warp4 AUTOTUNE=0
export SPEC_TOKENS=3 TEMPERATURE=0 COMPACT_GREEDY=on MAX_TOKENS=128
SPEC_METHODS='stock swifthead' BATCHES='1 8' OUT=results/v8_eagle3_smoke bash scripts/bench_speculative.sh
SPEC_METHODS='swifthead-both' COMPACT_GREEDY=audit BATCHES='1 8 32' MAX_TOKENS=64 OUT=results/v8_eagle3_audit bash scripts/bench_speculative.sh
SPEC_METHODS='stock swifthead swifthead-draft swifthead-both' BATCHES='1 2 4 8 16 32 64 128 256' OUT=results/v8_eagle3_e2e bash scripts/bench_speculative.sh
PROFILE_LIVE=1 SPEC_METHODS='stock swifthead-both' BATCHES='1 16 64 256' MAX_TOKENS=64 OUT=results/v8_eagle3_profile bash scripts/bench_speculative.sh
python3 scripts/report_live_profile.py results/v8_eagle3_profile
```

`stock` is native EAGLE3 (both native heads), `swifthead` accelerates target
only, `swifthead-draft` accelerates draft only, `swifthead-both` accelerates
both. Same draft checkpoint and speculative config across all four. The
standalone comparison can be re-run using `SPEC_METHOD=draft_model` and
`DRAFT_MODEL=Qwen/Qwen3-0.6B` with a distinct output directory. QUICK results
are throughput/acceptance screening, not accuracy evidence.

The existing profiler now also measures draft hidden-state combination,
prefill, decode, model forward, sample/logits, decode input preparation,
multistep decode and graph manager replay when the respective hooks exist.
Fully captured sub-stages do not run Python and are not individually timed;
use the graph manager replay spans. These are nested diagnostic stream spans,
not additive. No timing events added to normal benchmarks or inside capture.

Routes report `draft_speculative_method`, `draft_vocab_size`,
`draft_target_vocab_size`, `draft_mapping`, existing draft graph/padding
counters and actual candidate budget. Unsupported geometry fails explicitly.

## Validation

CPU tests cover offset/absolute mapping, duplicate/out-of-range mapping,
invalid local winners, native fallback without double mapping, graph-mode
wrapper logic and existing standalone logic. Real vLLM/CUDA graph capture,
checkpoint loading, GPTQ acceptance rate, speed and quality still need
qualification on the L40S host. This is not a claim of measured GPU speedup.
