# SwiftHead v8 TP2 evaluation overlay

Apply this overlay on top of `swifthead_v8_vector_refinement_overlay` from the directory containing `swifthead/`. No original Humming installation, weight quantizer, selector/refinement implementation, SPEC_TOKENS, or batch-size limit is changed.

## Scope

Experimental greedy TP2 on vLLM 0.34.0 V2 with the existing Qwen3 target and EAGLE3 draft. Both TP ranks use their own vocabulary shards, fit local SwiftHead assets, and tune their existing packed/Humming/compact routes independently. The independent target graphs contain only local projection. The draft's graph path uses the vLLM TP group collective. Native route remains disabled on sharded heads in the first experiment, so the existing full-shortlist fallback can maintain equal-width collective shapes. Non-greedy TP2 hybrid/graph support is not added. Existing TP1 behavior and ablation routes remain available.

`TP=2 DRAFT_TP=2` requests target and draft TP2 explicitly. vLLM must accept the draft model's layout. The actual draft lm_head TP size and vocab slice are recorded per rank. Replicated sampling is explicitly selected for both control and SwiftHead (`enable_batch_sharded_sampling=False`), the documented 0.34 default. No new batch-size ceiling. The per-rank candidate budgets remain 128 by default in the example; TP2 thus allows up to 256 candidate scores total, before local greedy reduction. Changing to 64 per rank is a separate ablation, not part of the main run.

For eligible greedy verification each rank reduces its local refined scores to its best candidate and sends one FP32 pair (score and global vocabulary ID, 8 bytes/row/rank). IDs below 2**24 are exactly represented. Tie-break is by smaller global ID. Compact verification consumes these rank winners. In `audit` mode, also gather the full shortlists and expand to the native verifier; compare emitted tokens and counts. This checks equality to the same approximate shortlist, NOT native full-head equivalence. Non-eligible paths keep existing full candidate exchange and fallback guards. EAGLE3 maps the winning draft ID to the target vocabulary after the global winner selection. vLLM's model collectives still apply. Rank-specific routes may differ; replicated request and coverage counters must still agree.

## Run

Inside the container, with both intended GPUs visible (confirm `nvidia-smi -L`):

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export DRAFT_MODEL=RedHatAI/Qwen3-8B-speculator.eagle3
export SPEC_METHOD=eagle3 TP=2 DRAFT_TP=2
export QUICK=1 PERSISTENT=1 MODEL_GRAPH=1 TARGET_HEAD_GRAPH=1
export TARGET_BITS=2 TARGET_CANDIDATES=128 DRAFT_BITS=2 DRAFT_CANDIDATES=128
export TARGET_COARSE_BACKEND=unified DRAFT_COARSE_BACKEND=unified
export SELECTOR=tune DRAFT_SELECTOR=tune REFINER=auto DRAFT_REFINER=auto
export AUTOTUNE=0 SWIFTHEAD_VECTOR_REFINE=0
export SPEC_TOKENS=3 TEMPERATURE=0 MAX_TOKENS=128
unset SWIFTHEAD_EPILOGUE_GEOMETRIES SWIFTHEAD_TARGET_EPILOGUE_GEOMETRIES SWIFTHEAD_DRAFT_EPILOGUE_GEOMETRIES
COMPACT_GREEDY=audit SPEC_METHODS="stock swifthead-both" BATCHES="1 8" MAX_TOKENS=64 OUT=results/v8_tp2_audit bash scripts/bench_speculative.sh
COMPACT_GREEDY=on SPEC_METHODS="stock swifthead-both" BATCHES="1 2 4 8 16 32 64 128 256" OUT=results/v8_tp2_e2e bash scripts/bench_speculative.sh
python3 scripts/report_tp_routes.py results/v8_tp2_e2e
python3 scripts/report_tp_scaling.py results/v8_unified_e2e results/v8_tp2_e2e
```

The TP1 baseline must match model, draft, sampling, max tokens, graph settings, and workload. To repeat under the same updated code, use `TP=1 DRAFT_TP=1` with a single GPU visible and a new output directory. If a previously used GPU_MEMORY_UTILIZATION was different, preserve it for both cases. Audit runs are not used as clean throughput measurements. `PROFILE_LIVE=1` with BATCHES="1 16 64 256" and a new OUT collects both ranks' stream spans. `target_gather_candidates` measures the target shortlist exchange; draft exchange is inside the model graph span. Profile runs are diagnostic, not clean throughput. If graph capture errors arise, run `MODEL_GRAPH=0 TARGET_HEAD_GRAPH=0` on both methods as a separate eager diagnostic, not a replacement for the matched graph run. Do not change speculative token count. Check both ranks' routes before interpreting any degradation.

## Validation

CPU regression suite: 182 passed, 42 skipped, 30 subtests passed. Python compilation and bash syntax check passed. Includes mocked rank collective, tie case, local-width difference, EAGLE3 global draft-ID mapping and padding, rank-local route count tests. CUDA/NCCL and actual vLLM TP2 graph execution are untested in the authoring environment (no GPU). This is an experimental evaluation overlay, not a measured GPU result.
