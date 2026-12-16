#!/usr/bin/env bash
set -euo pipefail
cd /workspace
if [[ -d swifthead ]]; then
  echo "ERROR: legacy nested swifthead/ directory found; use a clean flat-layout checkout." >&2
  exit 2
fi
python3 -m pip install --no-deps --no-build-isolation -e .
# Install only missing extras, do not replace the image's torch/CUDA stack.
for pkg in safetensors huggingface_hub datasets ninja; do
  if ! python3 -c "import $pkg" >/dev/null 2>&1; then
    python3 -m pip install "$pkg"
  fi
done
python3 -c 'import torch, triton, swifthead; print("torch",torch.__version__,"CUDA",torch.version.cuda,"triton",triton.__version__)'
command -v nvcc >/dev/null || echo 'WARNING: nvcc missing; CUDA JIT extensions need a CUDA developer image/toolkit' >&2
exec "$@"
