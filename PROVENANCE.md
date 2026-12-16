# Source provenance

SwiftHead integrates vLLM through its general plugin entry points. The Unified and Compact routes use an installed Humming package and prepare an isolated copy for the Compact epilogue. The optional FlashHead comparisons obtain upstream code separately. Checkpoint references are documented in the benchmark guide. [vLLM](https://github.com/vllm-project/vllm) · [Humming](https://github.com/vllm-project/humming) · [FlashHead](https://github.com/embedl/flash-head) · [Checkpoint references](docs/benchmarking.md#checkpoints)

## Historical extraction

Input: user-provided humming_lmhead archive. Only selected source files/sections were extracted. No third-party source was copied from its `third_party/` directory.

| New module | Original source / change |
| --- | --- |
| `quantization.py` | v059/packing.py, v059/head.py make/decode_rows, v056/packing.py pack, v064/quant.py scores/select. v0.4 generalizes the v064 residual-ranked split to 1.125/1.5-bit; old 3/4-bit modes retired. |
| `head.py` | v060/head.py mixed packing, reference and coarse; v061/head.py FP16 TC reference; v062/head.py MMA. Non-speed research branches removed; public API and route policy new. |
| `kernels/warp.cu`, `kernels/mma.cu` | v060/warp.cu (new compact output mode) and v062/mma.cu (unchanged). |
| `kernels/lut.py`, `activation.py`, `layout.py` | v060/kernels.py, v062/prepare.py, v062/layout.py. |
| `selection.py`, `kernels/selection.py`, `kernels/rescore.py` | v050/rescore.py, v050/kernels.py, v046/kernels.py candidate rescore; new compact-write variants. |
| `groupwise.py`, `groupwise_quant.py`, `kernels/groupwise.py` | v056/head.py, packing.py, kernels.py. |
| `native.py` | v046/head.py Humming layer creation and native INT4, with certificate and plugin references removed. Optional 2/3 API is backend-dependent and not benchmarked. |
| `assets.py` | v064/prepare.py, v065 data-free asset semantics, hs142_mixed/worker.py loader, generalized validation. |
| `benchmarks/run.py`, `worker.py`, `common.py`, `report.py`, `gpu_smoke.py` | hs142_mixed; isolated workers, train/holdout tuning protocol; extended bit options, merged benchmark and new sampled comparison against the same sampler. |
| `benchmarks/flashhead.py`, `clustering.py`, `kernels/flash_sparse.py` | hs140_compare/paths.py FlashIndex/compact_result, hs140_compare/clusters.py get_flash, v053/cluster.py independent balanced spherical clustering, hs140_compare/kernels.py flash_sparse. |
| `sampler.py`, `kernels/sampler.py` | Compact buffer interface and per-row sampling design from v120_eval/sampler.py, sampler_kernels.py and hs133_dispatch/path.py; new non-certified inverse-CDF implementation. Original certified Gumbel, interval and fallback kernels not copied. |
| `benchmarks/metrics.py` | v058/metrics.py mathematical distribution comparison. |
| `benchmarks/common.py` CUDA graph and hash helpers | hs129_lt/native.py capture; v105_eval/common.py sha/gpu_snapshot. |
| `benchmarks/capture.py`, `capture_rows.py` | v088/prefill_hook.py and prefill_rows.py; local driver newly written. |

No INT5 certificate, rounding-bound, interval, conditional fallback, sampler certification, or unrelated sparse Linear implementation is needed. Legacy vXXX and hsXXX modules are not runtime dependencies.

FlashHead: Embedl, https://github.com/embedl/flash-head . The comparison retains the archive's independent adapter and can load upstream `block_sparse_logits` only from a separately obtained checkout. The uploaded upstream `fused.py` SHA-256 was `5c6614121753c800949a05fa7791c0fd6e05517ea507370c2918da0b006d4f92`; the archive did not provide a verified upstream commit ID. Actual loaded file hash is recorded in each official run. Upstream is under the Embedl Models Community License Agreement in the supplied archive, which contains restrictions including competitor use, large organizations' commercial use, and hosted service use. Do not assume it is OSI-approved open source or that permission to use/distribute it is automatic. No license opinion is implied here.

### v0.3 evaluation modes

Original built-in prompts and task scorer are new. Decode capture extends the existing stock capture hook. The experimental vLLM V2 adapter uses the original `v120_eval/live.py` runner ABI and `v120_eval/policy.py` scheduler guards, with SwiftHead compact candidates and sampler instead of the certified head. No INT5 path or audit/interval machinery is imported. FlashHead E2E uses the existing independent SIMT adapter.
