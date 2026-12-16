# SwiftHead v8: standalone draft model graph experiment

Apply the overlay from the **parent of the flat `swifthead/` checkout**.
Base: v5 flat full + v6 norm/3bit + v7 objective search + v7 selector auto.
No existing research modes were removed, and no CUDA/Triton source was edited.

## Experiment

vLLM 0.34.0 V2, Qwen3-8B-GPTQ-Int4 target, Qwen3-0.6B FP16 drafter.
This extension is experimental and the CUDA graph draft route is TP1 only.
Existing eager draft and target TP support is preserved. Requires both model
snapshots in the mounted Hugging Face cache. Draft graph uses PyTorch topk
by default (SM12x also uses PyTorch outside capture). The target continues
architecture-aware `auto` selector selection. Explicit draft `flash` is not
qualified for captured graphs. No changes to verification or proposal policy.
Draft model may use tied embedding/head weights; the original weights are kept.

In model-graph mode the draft candidate projection, FP16 rescore, and argmax
are captured by vLLM along with its own draft forward. Unlike the old adapter,
no stock sampler is baked into this graph. Prewarm the existing kernels for
M=1..batch_size; the captured draft uses a fixed default kernel configuration
(no runtime autotuning, synchronization, or independent graph replay inside
capture). `--head-autotune` still applies to the target head outside capture.
A device scalar increments inside each captured draft sample, measuring actual
physical graph rows (including padding). The increment adds a small GPU
operation per captured sample; the counter is read/reset only outside timed
LLM.generate. Unsupported graph geometry fails closed. The target path still
uses dense scatter of compact candidate scores for native rejection sampling;
no claim of exact target equivalence when target approximation is enabled.

The new report compares against both AR stock and speculative stock. It
includes acceptance rate, mean accepted length (1 + accepted/draft steps),
accuracy, exact sequence match, and target/draft physical route coverage.
Exact sequence match is empirical, not proof of native distribution equality.
Missing acceptance metrics are shown as '-'. Draft graph coverage is not
acceptance rate. Use `--require-draft-graph` to reject a run with zero observed
captured draft rows. Existing `--profile-live` now also hooks draft.propose
and target rejection_sampler.forward if present, outside graph capture;
these diagnostic spans can overlap. Keep profiling off for primary results.

## Commands (inside container)

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export DRAFT_MODEL=Qwen/Qwen3-0.6B
# smoke (all methods, no AR control, no target autotune)
OUT=results/v8_smoke LIMIT=8 MAX_TOKENS=512 TARGET_BITS=1 TARGET_CANDIDATES=128 \
  AUTOTUNE=0 INCLUDE_NONSPEC=0 bash scripts/bench_speculative.sh
# primary quality experiment
OUT=results/v8_quality LIMIT=128 BATCHES='1 2 4 8 16' TARGET_BITS=2 TARGET_CANDIDATES=512 \
  bash scripts/bench_speculative.sh
# turbo target experiment
OUT=results/v8_turbo LIMIT=128 BATCHES='1 2 4 8 16' TARGET_BITS=1 TARGET_CANDIDATES=128 \
  bash scripts/bench_speculative.sh
python3 scripts/report_speculative.py results/v8_quality
```

Each run uses a new output directory. Override `SPEC_TOKENS=1`, `3`, `5`, etc.
`MODEL_GRAPH=0` retains eager mode. `PROFILE_LIVE=1` is diagnostic only.
Defaults are greedy target and greedy draft. For stochastic experiments set
`TEMPERATURE=0.6 TOP_K=20 TOP_P=0.95` separately. Stock/draft-only comparisons
should be checked against the same speculative configuration; non-speculative
and speculative greedy runs can also differ due to floating-point batch shapes.
The v6/v7 norm-weighted fitting and objective search remain available offline;
this patch intentionally does not change live fitting or asset identities.

Validation: CPU unit tests and CLI syntax checked; vLLM runtime/GPU compilation,
CUDA graph capture and replay with actual GPU, and performance are untested here.
Upstream reference: https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator/
