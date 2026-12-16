#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:=JunHowie/Qwen3-8B-GPTQ-Int4}"
mode=${1:-speed}; if (($#)); then shift; fi
case "$mode" in
  speed|prompts)
    : "${OUT:=results/$mode}"
    if [[ "$mode" == speed ]]; then kind=synthetic; flags=(--speed-only); else kind=prompts; flags=(); fi
    if [[ -z ${CAPTURE:-} ]]; then
      CAPTURE=$(python3 -m swifthead.benchmarks.prepare_capture --model "$MODEL" --mode "$kind" \
        --rows "${ROWS:-2048}" --seed "${CAPTURE_SEED:-42}" --decode-tokens "${DECODE_TOKENS:-64}" --chunk-tokens "${CHUNK_TOKENS:-512}")
    fi
    export MODEL CAPTURE OUT
    bash scripts/compare_all.sh "${flags[@]}" "$@"
    ;;
  dataset)
    : "${OUT:=results/dataset}"
    python3 -m swifthead.benchmarks.evaluate --model "$MODEL" --out "$OUT" "$@"
    ;;
  *) echo 'Usage: scripts/bench.sh {speed|prompts|dataset} [benchmark options]' >&2; exit 2;;
esac
