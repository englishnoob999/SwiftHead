#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:=JunHowie/Qwen3-8B-GPTQ-Int4}"
extra=()
if [[ -z ${CAPTURE:-} ]]; then
  CAPTURE=$(python3 -m swifthead.benchmarks.prepare_capture --model "$MODEL" --mode synthetic --rows "${ROWS:-2048}" --seed "${CAPTURE_SEED:-42}")
  extra+=(--speed-only)
fi
: "${OUT:=results/compare_all}"
mkdir -p "$OUT"
failed=()
for bits in 1 1.125 1.25 1.5 2 3; do
  if ! python3 -m swifthead.benchmarks.run --model "$MODEL" --capture "$CAPTURE" \
    --bits "$bits" --methods mixed --out "$OUT/bit_$bits" "${extra[@]}" "$@"; then
    failed+=("bit_$bits")
  fi
done
if ! python3 -m swifthead.benchmarks.run --model "$MODEL" --capture "$CAPTURE" \
  --methods flashhead --out "$OUT/flashhead" "${extra[@]}" "$@"; then
  failed+=(flashhead)
fi
if ((${#failed[@]})); then
  printf '[swifthead] failed runs: %s\n' "${failed[*]}" >&2
  printf '[swifthead] aggregate not updated; any previous aggregate is stale. Inspect subdirectories and resume.\n' >&2
  exit 1
fi
python3 -m swifthead.benchmarks.merge "$OUT"
