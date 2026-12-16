# v8 hybrid coarse backend (experimental)

Apply this overlay on top of `swifthead_v8_humming_profile_overlay` and the preceding
persistent/exact32 overlays. Existing `packed` backend remains the default.
No existing CUDA kernels, study paths, or quality evaluation modes are removed.

- `packed`: legacy SwiftHead only.
- `auto`: on SM89 with humming-kernels installed, reuse the verified `wide/fp8`
  Projection from profile_humming. W2A8 for 1-bit codes, W3A8 for 2-bit codes;
  wider mixed partitions retain each original codebook. The original packed
  head and FP16 weights remain resident. Extra Humming packed weights are charged
  to model allocations. Auto on other SMs or missing humming uses packed and
  reports why. Humming initialization, preflight or CUDA failures are not hidden.
- `humming`: force the wide/fp8 option for prepared shapes, including M=1, as an
  ablation. Explicit selection can try other architectures. Unknown shapes use
  packed rather than invoking an unprepared backend in a CUDA capture.

Auto compares full candidate path (including input conversion, selection, FP16
refinement, and greedy argmax when appropriate), not just GEMM. For M>2 it
also compares a small set of packed rp alternatives (1/2/4/8 where appropriate),
with same-candidate qualification on x and -x. Timing uses CUDA events; for
captured paths it uses temporary standalone graph replay. Humming needs a
2% latency advantage to replace the current winner. Auto requires no decrease
in aggregate refined top1 match and <=0.5 percentage point candidate recall
loss vs packed on up to 16 rows each of x and -x, with native FP16 as reference.
This is only an empirical screen, not a distribution or exactness guarantee.
Forced Humming reports this screen but does not use it as a veto.

Target independently chooses each prepared Graph capacity. Draft chooses each
prewarmed physical shape before vLLM capture (no nested graph, no runtime tuning).
M<=32 exact sizes and larger buckets remain unchanged. Graph replay checks on
Target remain in place; draft padding guard and input initialization retained.
For hybrid experiments use TP1. Standalone draft_model only; EAGLE3 mapping is not
implemented here. No automatic Native dense switching, no Humming affine fusion,
no persistent autotuning cache. `AUTOTUNE=0` skips the legacy exhaustive sweep,
not the small hybrid search. Tuning and the additional Humming weights add startup
cost and memory. Use a separate output directory for every run.

## Fast dispatcher profile

```
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
python3 -m swifthead.benchmarks.profile_hybrid --model "$MODEL" --bits 2 \
  --candidates 512 --m 1 8 16 32 64 128 256 512 1024 --mode graph \
  --backend auto --out results/v8_hybrid_target
python3 -m swifthead.benchmarks.profile_hybrid --model Qwen/Qwen3-0.6B --bits 1 \
  --candidates 128 --m 1 8 16 32 64 128 256 512 --mode graph --greedy \
  --backend auto --out results/v8_hybrid_draft
```

Profile uses synthetic states unless --hidden supplied; timings and decisions
are written to profile.csv and selection.json. Native comparison includes argmax
only with --greedy. Live choices are made independently, not imported from this
profile. No vLLM launch required.

## Persistent E2E

```
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export DRAFT_MODEL=Qwen/Qwen3-0.6B
QUICK=1 PERSISTENT=1 TARGET_HEAD_GRAPH=1 AUTOTUNE=0 \
TARGET_COARSE_BACKEND=auto DRAFT_COARSE_BACKEND=auto \
OUT=results/v8_hybrid_smoke BATCHES="1 8 32" MAX_TOKENS=64 \
TARGET_BITS=2 TARGET_CANDIDATES=512 DRAFT_BITS=1 DRAFT_CANDIDATES=128 \
SPEC_TOKENS=3 bash scripts/bench_speculative.sh
```

Inspect warmup.json / routes.json (info.target_hybrid / info.draft_hybrid) for
shape decisions, candidate timings, quality and preflight; summary.json counts
actual target_humming_rows and draft_humming_rows (draft counts physical rows,
including padding), and their packed counterparts. Counters are enabled for
hybrid modes; legacy packed mode has zero in those new fields. No GPU validation
in this package build; run smoke before extended benchmarking.
