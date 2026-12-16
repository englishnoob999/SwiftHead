#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Read and accept upstream terms before invoking. Explicit opt-in only.
if [[ ${1:-} != --accept-upstream-license ]]; then
  echo 'Review https://github.com/embedl/flash-head/blob/master/LICENSE before use.' >&2
  echo 'Usage: scripts/install_official_flashhead.sh --accept-upstream-license [git commit]' >&2; exit 2
fi
shift
bash scripts/fetch_flashhead.sh "$@"
# Install from pinned checkout, not editable; don't change the torch/vLLM environment.
# VCS direct URL records commit in installed package metadata.
rev=$(git -C third_party/flash-head rev-parse HEAD)
python3 -m pip install --no-deps --no-build-isolation "flash-head @ git+file://$(realpath third_party/flash-head)@$rev"
python3 -m pip show flash-head
