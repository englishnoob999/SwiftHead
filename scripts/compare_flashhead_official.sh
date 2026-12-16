#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:=JunHowie/Qwen3-8B-GPTQ-Int4}"
: "${OUT:=results/flashhead_upstream_kernel}"
: "${CAPTURE:?Set CAPTURE to the existing comparison capture for paired measurements}"
: "${FLASHHEAD_REPO:=third_party/flash-head}"
if [[ ! -f "$FLASHHEAD_REPO/src/flash_head/fused.py" ]]; then
  echo 'Upstream missing. Review its license and run bash scripts/fetch_flashhead.sh first.' >&2; exit 2
fi
python3 -m swifthead.benchmarks.run --model "$MODEL" --capture "$CAPTURE" --out "$OUT" \
  --methods flashhead --batch-sizes 1 2 4 8 16 --flash-backends official --flash-precisions fp16 \
  --flash-probes 64 128 256 512 1024 2048 --operation sample --sampling 0.6:20:0.95 \
  --flashhead-repo "$FLASHHEAD_REPO" "$@"
