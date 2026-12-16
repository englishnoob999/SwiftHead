#!/usr/bin/env bash
# Matched non-speculative and speculative controls. Run inside the container.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:=JunHowie/Qwen3-8B-GPTQ-Int4}"
# Preserve the old default; opt in with SPEC_METHOD=eagle3.
: "${SPEC_METHOD:=draft_model}"
case "$SPEC_METHOD" in
    draft_model) : "${DRAFT_MODEL:=Qwen/Qwen3-0.6B}" ;;
    eagle3) : "${DRAFT_MODEL:=RedHatAI/Qwen3-8B-speculator.eagle3}" ;;
    *) echo "Unsupported SPEC_METHOD=$SPEC_METHOD" >&2; exit 2 ;;
esac
: "${OUT:=results/swifthead_v8_spec}"
: "${BATCHES:=1}"
# QUICK=1 is a screening benchmark, not the original accuracy evaluation.
: "${QUICK:=0}"
: "${PERSISTENT:=0}"
: "${TARGET_HEAD_GRAPH:=$PERSISTENT}"
if [[ "$QUICK" == 1 ]]; then
    : "${MAX_TOKENS:=128}"
    : "${WARMUP_TOKENS:=16}"
    : "${AUTOTUNE:=0}"
    : "${INCLUDE_NONSPEC:=0}"
    : "${SPEC_METHODS:=stock swifthead-both}"
else
    : "${LIMIT:=32}"
    : "${MAX_TOKENS:=1024}"
    : "${WARMUP_TOKENS:=32}"
    : "${SPEC_METHODS:=stock swifthead-draft swifthead swifthead-both}"
fi
: "${MAX_MODEL_LEN:=4096}"
: "${SPEC_TOKENS:=3}"
: "${TP:=1}"
: "${DRAFT_TP:=$TP}"
: "${TARGET_BITS:=2}"
: "${TARGET_CANDIDATES:=512}"
: "${DRAFT_BITS:=2}"
: "${DRAFT_CANDIDATES:=128}"
: "${SELECTOR:=auto}"
: "${DRAFT_SELECTOR:=auto}"
: "${REFINER:=warp4}"
: "${DRAFT_REFINER:=warp4}"
: "${TARGET_COARSE_BACKEND:=packed}"
: "${DRAFT_COARSE_BACKEND:=packed}"
: "${GPU_MEMORY_UTILIZATION:=0.8}"
: "${AUTOTUNE:=1}"
: "${MODEL_GRAPH:=1}"
: "${PROFILE_LIVE:=0}"
: "${PROFILE_HEAD_STAGES:=0}"
: "${COMPACT_GREEDY:=off}"
: "${INCLUDE_NONSPEC:=1}"
: "${TEMPERATURE:=0}"
: "${TOP_K:=20}"
: "${TOP_P:=0.95}"
export MODEL DRAFT_MODEL SPEC_TOKENS SPEC_METHOD TP DRAFT_TP
SPEC=$(python3 - <<'PY'
import json,os
method=os.environ['SPEC_METHOD']
print(json.dumps(dict(method=method, model=os.environ['DRAFT_MODEL'],
    num_speculative_tokens=int(os.environ['SPEC_TOKENS']), draft_sample_method='greedy',
    draft_tensor_parallel_size=int(os.environ['DRAFT_TP']),
    use_local_argmax_reduction=(method=='draft_model'))))
PY
)
read -r -a bits <<< "$TARGET_BITS"
read -r -a spec_methods <<< "$SPEC_METHODS"
common=(--dataset gsm8k --max-tokens "$MAX_TOKENS"
        --max-model-len "$MAX_MODEL_LEN" --bits "${bits[@]}"
        --candidates "$TARGET_CANDIDATES" --draft-bits "$DRAFT_BITS"
        --draft-candidates "$DRAFT_CANDIDATES" --selector "$SELECTOR"
        --draft-selector "$DRAFT_SELECTOR" --refiner "$REFINER" --draft-refiner "$DRAFT_REFINER" --target-coarse-backend "$TARGET_COARSE_BACKEND"
        --draft-coarse-backend "$DRAFT_COARSE_BACKEND" --temperature "$TEMPERATURE"
        --compact-greedy "$COMPACT_GREEDY" --top-k "$TOP_K" --top-p "$TOP_P" --disable-thinking --seed 42
        --warmup-tokens "$WARMUP_TOKENS" --tensor-parallel-size "$TP"
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
if [[ $QUICK == 1 ]]; then common+=(--quick-bench); fi
if [[ $TARGET_HEAD_GRAPH == 1 ]]; then common+=(--target-head-graph); fi
if [[ $MODEL_GRAPH == 1 ]]; then common+=(--allow-model-graph); fi
if [[ $AUTOTUNE == 1 ]]; then common+=(--head-autotune); fi
if [[ $PROFILE_LIVE == 1 ]]; then common+=(--profile-live); fi
if [[ $PROFILE_HEAD_STAGES == 1 ]]; then common+=(--profile-head-stages); fi
base="$OUT"
spec_extra=()
if [[ $MODEL_GRAPH == 1 ]]; then
    for method in "${spec_methods[@]}"; do
        if [[ "$method" == swifthead-draft || "$method" == swifthead-both ]]; then
            spec_extra+=(--require-draft-graph)
            break
        fi
    done
fi
if [[ $PERSISTENT == 1 ]]; then
    if [[ $QUICK != 1 ]]; then echo 'PERSISTENT=1 requires QUICK=1' >&2; exit 2; fi
    read -r -a batches <<< "$BATCHES"
    if [[ $INCLUDE_NONSPEC == 1 ]]; then
        OUT="$base/ar" bash scripts/bench.sh dataset "${common[@]}" \
            --persistent-batches "${batches[@]}" --methods stock swifthead
    fi
    OUT="$base/spec" bash scripts/bench.sh dataset "${common[@]}" \
        --persistent-batches "${batches[@]}" --methods "${spec_methods[@]}" \
        --speculative-config "$SPEC" "${spec_extra[@]}"
    python3 scripts/report_speculative.py "$base"
    exit 0
fi
for m in $BATCHES; do
    limit="${LIMIT:-$m}"
    if [[ $INCLUDE_NONSPEC == 1 ]]; then
        OUT="$base/m${m}/ar" bash scripts/bench.sh dataset "${common[@]}" \
            --batch-size "$m" --limit "$limit" --methods stock swifthead
    fi
    OUT="$base/m${m}/spec" bash scripts/bench.sh dataset "${common[@]}" \
        --batch-size "$m" --limit "$limit" --methods "${spec_methods[@]}" \
        --speculative-config "$SPEC" "${spec_extra[@]}"
done
python3 scripts/report_speculative.py "$base"
