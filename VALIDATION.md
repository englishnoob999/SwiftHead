# Validation (authoring environment)

## Standalone greedy draft head revision

- The full Windows CPU suite ran 52 tests. 45 passed, including all four new draft tests. The same seven existing model-cache cases stopped during symbolic-link setup with WinError 1314.
- A two-process CPU Gloo check passed the draft winner reduction on both ranks. The unit tests also exercised the scoped draft sampler, native fallback, benchmark arguments and acceptance counters.
- Native vLLM execution, CUDA kernels, NCCL, actual draft acceptance and end-to-end performance remain unmeasured.

## Tensor parallel and speculative decoding revision

- Windows CPU environment with PyTorch 2.12.1+cpu. All six new tests passed, covering sharded vocabulary offsets and padding, greedy tie resolution, verifier logits, speculative scheduler metadata, worker coverage reporting and benchmark argument parsing.
- A separate two-process CPU Gloo check passed on both ranks. It exercised candidate all-gather and checked global token IDs and verifier logits.
- The full suite ran 48 tests. 41 passed. The seven existing model-cache cases stopped in setup with Windows WinError 1314 when creating symbolic links.
- Live vLLM 0.34.0 execution, NCCL on multiple GPUs, draft acceptance on CUDA and performance measurements are pending.

## Original validation

- Python source compilation: passed.
- `python -m unittest discover -s tests -v`: 15 tests passed (CPU torch 2.10.0+cpu).
- Compared the refactored 1.25-bit implementation directly to original `v064.quant.fit(w,'residual',.25,2).prepare_mma()` on CPU (seed 65, FP16 weights 128×256). Seven buffers matched exactly: packed, scales, beta, mapping, rowgroup, indices, packed_mma. Three CPU outputs matched exactly: standard reference, POPC activation reference, FP16 MMA reference.
- Additional CPU tests cover all five bit widths, M=1/2/4/8/16, approximate tail preservation, truncated tail count, selected-row reference error, asset save/load and identity mismatch, independent FlashHead adapter clustering and candidate mapping, and sampling metrics/Pareto.
- GPU unavailable; no Triton installed in authoring environment. CUDA compilation, CUDA Graph replay, Humming/FlashInfer support, official FlashHead backend, live vLLM capture, Docker image and real model timing/quality have NOT been validated. `gpu_smoke.py` is supplied for the target GPU.
- No numerical speed or language-model quality result is claimed for the new 3/4-bit LUT extension. CPU checks are not certification of exact inference. Existing v142 outputs are not new measured results.

## Compact sampler revision (0.2.0.dev0)

- Reopened original archive: v120 introduced batched compact certified sampler; v133/v137 reuse it for INT5. Latest mixed v142 explicitly excludes RNG and sampling from timing. No ready-made mixed 1.25-bit + compact sampler implementation located in the supplied archive.
- New compact-write paths share the original FP16 refinement arithmetic. CPU tests compare compact output to old truncated output across five bit widths and M=1/2/4/8/16, exercise greedy, ties, sampling support and invalid arguments, and check frequency against the mathematical reference on 1000 stratified uniforms.
- Added GPU smoke for compact rescore (warp4/8, tiled, individual), direct sampler, non-power-of-two and large lists, greedy, and graph replay. **Not run**: no CUDA/Triton available. New CUDA/Triton code is source-reviewed and Python-syntax checked only. Actual performance, device RNG graph behavior, and live vLLM integration are unverified.
- Default benchmark now times sampled token output; `--operation head` retains the previous ablation. Uniform RNG generation and input copies are excluded from measured graph time. This is not a vLLM E2E benchmark or reproduction of v120's original Gumbel distribution/RNG implementation.

## Host Hugging Face cache fix

- 18/18 CPU tests passed, including actual local-only Hub lookup using a temporary refs/snapshots/blobs cache with a relative symlink, missing cache entry, missing absolute model directory, and missing config.json.
- Docker Compose runtime and the target host's real model cache were not available for validation. No GPU code was changed.

## v0.3 evaluation modes overlay

- CPU: `python -m unittest discover -s tests -v` — 30/30 passed (including the previous 22 tests). Added tests for cached synthetic generation/reuse with a real tiny safetensors fixture, decode manifest ingestion, prompt bank, optional capture CLI, GSM8K/MATH-500/MMLU-Pro answer normalization, and restricted scheduler policy.
- Python compileall, Bash syntax, CLI help checked. No CUDA device or live vLLM available here; Triton live RNG, actual stock decode capture, direct V2 sampling, FlashHead E2E, dataset downloading and throughput/accuracy results are not validated on GPU. The V2 adapter follows the ABI in the supplied v120 source; it has explicit runtime version/geometry checks and a measured fast-route coverage gate. Default both methods use eager evaluation, not CUDA Graph E2E.
- Suggested GPU qualification: `OUT=results/smoke_gsm8k bash scripts/bench.sh dataset --dataset gsm8k --limit 5 --methods stock swifthead --bits 1.25 --batch-size 1 --max-tokens 128`; inspect `swifthead_1.25/warmup.json`, `routes.json`, `accuracy.csv`. The small run is only a smoke test. If the warmup records no fast rows, do not interpret the run as accelerated. Then run the desired full evaluation with a fresh OUT.

## v0.4 mixed-width extension

- Reconstructed the v3 tree by applying all supplied overlays in order (including the SM-specific JIT build fix). Ran 37 CPU unit tests successfully on PyTorch 2.10.0+cpu. New tests cover exact 32-aligned partitions, residual-ranked selection, MMA packing and zero padding, asset metadata/round-trip, retired-width rejection and CLI defaults. All five widths exercise compact sampling for M=1,2,4,8,16 on CPU.
- Compared unchanged v3 against v0.4 on seeded FP16 65x256 weights and 16x256 inputs (two fitting iterations). For 1, 1.25 and 2 bits, all eight named buffers (including the retained FP16 weight) and the three CPU reference projections were bit-identical.
- CUDA source is unchanged. GPU compilation, execution, latency, task accuracy and actual CUDA Graph replay of the new layouts are NOT verified here. Updated gpu_smoke covers every supported width with both POPC and MMA, including independently padded partitions. Existing successful measurements can be resumed only with identical settings; new automatic dispatch is not measured by the old explicitly routed benchmark.

## v6 norm proxy and 3-bit experiment

- 62 CPU tests run: 61 passed, 1 CUDA-dependent test skipped (PyTorch 2.10 CPU). CUDA compilation, GPU numerical checks, recall and runtime measurement remain unverified.
- Existing 1/2-bit CUDA source files and extension names unchanged. 3-bit uses separate warp3/mma3 extensions.
- Offline `--importance rmsnorm` fits weighted L2 and weights mixed-channel residual scores by the squared final RMSNorm scale. Uniform remains the default; offline assets are cached separately with the norm hash. Live dataset fitting still uses uniform importance.
- No old comparison or ablation path removed.
