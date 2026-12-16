# Historical source bundle notes (v0.4)

This is a complete source tree, not an overlay. Extract into a clean directory;
no historical humming_lmhead or SwiftHead checkout is required. The v0.4
bundle consolidated the following research overlays in order:

1. swifthead_v2.tar.gz
2. swifthead_v2_hf_cache_overlay.tar.gz
3. swifthead_v2_partial_cache_overlay.tar.gz
4. swifthead_v3_eval_overlay.tar.gz
5. swifthead_v3_cuda_arch_overlay.tar.gz
6. swifthead_v4_mixed_bits_overlay.tar.gz
7. swifthead_v4_official_flashhead_overlay.tar.gz
8. swifthead_v4_official_model_overlay.tar.gz

No algorithm changes were made while consolidating these updates. The bundle
contains the Docker Compose configuration, package source, CUDA source files,
benchmark scripts, tests, and documentation. Model weights, generated assets,
credentials, results, compiled files and upstream third-party repositories are
not included. Install separately licensed dependencies and download models as
needed; this is not an offline dependency bundle.

## Validation of the merged tree

- CPU unittest discovery: 42 tests passed (PyTorch 2.10.0+cpu).
- Python compileall: passed.
- All bundled shell scripts: bash -n passed.
- Python wheel build (no dependencies, no build isolation): passed.
- CLI help for run, capture, evaluate, official_match: passed.
- No GPU or Docker engine available for execution in the validation environment.
  CUDA JIT build, actual GPU execution and upstream plugin compatibility remain
  unverified. See OFFICIAL_COMPARISON.md for version/API constraints.

## Clean installation

Copy .env.example to .env and set HF_CACHE_DIR to an existing host Hugging Face
root directory containing hub/. Start the `swifthead` service using Docker Compose.
See README.md for general usage and OFFICIAL_COMPARISON.md for the same-model,
full upstream FlashHead E2E comparison. The kernel-only comparison is separate.
