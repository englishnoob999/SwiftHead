#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Avoid compose's default JunHowie MODEL. Explicitly specify OFFICIAL_MODEL if desired.
: "${OFFICIAL_MODEL:=embedl/Qwen3-1.7B-FlashHead-W4A16}"
: "${OUT:=results/official_match}"
python3 -m swifthead.benchmarks.official_match --model "$OFFICIAL_MODEL" --out "$OUT" "$@"
