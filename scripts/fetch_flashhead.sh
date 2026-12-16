#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
repo=third_party/flash-head
if [[ ! -d "$repo/.git" ]]; then
  git clone https://github.com/embedl/flash-head.git "$repo"
fi
if [[ $# -gt 0 ]]; then
  git -C "$repo" fetch origin "$1"
  git -C "$repo" checkout --detach FETCH_HEAD
fi
git -C "$repo" rev-parse HEAD
printf 'Review upstream LICENSE before use or redistribution. No upstream package is installed.\n'
