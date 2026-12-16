# SwiftHead vLLM plugin

SwiftHead registers as the `swifthead_live` general plugin on vLLM 0.34.0. Install the SwiftHead package in the same environment as vLLM. The existing Docker Compose entrypoint installs it in editable mode. The general plugin is disabled by default. The existing benchmark JSON contract still takes precedence when `SWIFTHEAD_LIVE_CONFIG` is set. [vLLM 0.34.0 plugin system](https://docs.vllm.ai/en/v0.34.0/design/plugin_system/)

## Start a server

In the Compose `swifthead` container, start the target plugin on one GPU. The default Unified backend requires a compatible Humming installation. Use the cached Qwen3 checkpoint from the [benchmark guide](benchmarking.md#checkpoints). Set `HF_CACHE_DIR` to the host Hugging Face cache directory and run `docker compose up -d swifthead` followed by `docker compose exec swifthead bash`.

```bash
export MODEL="$HF_HUB_CACHE/models--JunHowie--Qwen3-8B-GPTQ-Int4/snapshots/f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3"
CUDA_VISIBLE_DEVICES=0 USE_SWIFTHEAD=1 vllm serve "$MODEL" \
  --dtype half --max-model-len 4096 --max-num-seqs 8 \
  --served-model-name swifthead --host 0.0.0.0 --port 8000
```

If you already use a `VLLM_PLUGINS` allowlist, include `swifthead_live`. For `unified` and `compact`, the plugin prepares the isolated Humming copy when vLLM loads the plugin and passes it to local workers. These backends require a compatible Humming installation and a fresh process that loads SwiftHead before Humming. [vLLM 0.34.0 serve arguments](https://docs.vllm.ai/en/v0.34.0/cli/serve/)

To check whether an installed Humming package exposes the source patterns required by the isolated epilogue, run `python -c 'from swifthead.live_epilogue import find_source, patched_sources; patched_sources(find_source())'` in the serving environment. This checks the source patch anchors. The Humming revision used for the original measurements was unavailable for the release record. [Humming project](https://github.com/vllm-project/humming)

For EAGLE3, set `USE_SWIFTHEAD=1 SWIFTHEAD_MODE=both` and add the following argument to `vllm serve`. Substitute the cached draft snapshot path as needed. For local TP2, expose both GPUs and add `--tensor-parallel-size 2 --distributed-executor-backend mp --disable-batch-sharded-sampling` and `"draft_tensor_parallel_size":2` in the JSON.

```bash
--speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3,"draft_sample_method":"greedy","use_local_argmax_reduction":false}'
```

## Environment settings

| Variable | Default | Values |
| --- | --- | --- |
| `USE_SWIFTHEAD` | `0` | `0`, `1`. Takes precedence over the earlier `SWIFTHEAD_ENABLED` spelling |
| `SWIFTHEAD_MODE` | `target` | `target`, `draft`, `both` |
| `SWIFTHEAD_BITS`, `SWIFTHEAD_DRAFT_BITS` | `1.25` / `2` | `1`, `1.125`, `1.25`, `1.5`, `2`, `3` |
| `SWIFTHEAD_CANDIDATES`, `SWIFTHEAD_DRAFT_CANDIDATES` | `128` | Positive candidate count per rank |
| `SWIFTHEAD_COARSE_BACKEND`, `SWIFTHEAD_DRAFT_COARSE_BACKEND` | `unified` | `packed`, `auto`, `humming`, `unified`, `compact` |
| `SWIFTHEAD_SELECTOR`, `SWIFTHEAD_DRAFT_SELECTOR` | `tune` | Existing selector names, including `radix`, `tune`, `tune-local` |
| `SWIFTHEAD_REFINER`, `SWIFTHEAD_DRAFT_REFINER` | `auto` / `warp4` | Existing refiner names, including `tiled`, `sorted4`, `auto` |
| `SWIFTHEAD_TARGET_HEAD_GRAPH` | `1` | `0`, `1`. Enables independent target-head graph replay |
| `SWIFTHEAD_MAX_HEAD_ROWS` | `32` | Positive cap on independent target-head warmup rows and eager draft warmup rows. Larger batches use the fallback path |
| `SWIFTHEAD_COMPACT_GREEDY` | `on` | `on`, `off`, `audit`. Controls greedy target verification |
| `SWIFTHEAD_FIT_ITERS` | `6` | Positive fitting iteration count |

The serving adapter currently targets local TP1/TP2, untied FP16 Qwen3 heads, ordinary autoregressive decoding and standard EAGLE3 with greedy proposals. Unsupported server configurations fail during setup. The target path uses stock sampling for requests outside the existing eligibility rules, including nonzero temperature, logprobs, penalties, and grammar constraints. Draft acceleration affects greedy proposals. Target acceleration changes the reference distribution by sampling from the shortlist.

The serving preset captures independent SwiftHead target-head graphs by default. Set `SWIFTHEAD_TARGET_HEAD_GRAPH=0` to run the target head without its local graphs. vLLM's model-wide graph settings remain controlled by its own CLI and compilation config.

Unified route tuning uses the route cache by default (`SWIFTHEAD_ROUTE_CACHE_MODE=on`). The older head autotuner, vector refiners, and detailed route logging are off by default. Leaving the global and role-specific `SWIFTHEAD_*EPILOGUE_GEOMETRIES` variables unset uses the built-in geometry set. To run in an environment without Humming, set `SWIFTHEAD_COARSE_BACKEND=packed` for the target and `SWIFTHEAD_DRAFT_COARSE_BACKEND=packed` for an enabled draft.

## Verify the new serving path

The existing GPU benchmark results cover the shared head runtime. This check exercises plugin discovery and a request through the new HTTP serving path. Compose publishes port 8000 on the host loopback. With the server listening, run this from the Docker host:

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"swifthead","prompt":"Continue with consecutive integers, separated by spaces: 1 2 3 4 5","temperature":0,"ignore_eos":true,"max_tokens":32}'
```

Expect a successful completion, `[swifthead live] ready` at startup, and `[swifthead live] serving target decode` during the request.

## Server measurements

The reported ON/OFF server comparison used 1,024 input tokens and 1,024 output tokens per request. `C` is concurrent requests. Each setting has one reported run, and both configurations completed all 504 requests. The full [server measurement table](data/serve-on-off-1024.csv) preserves the reported values. Model revision, hardware, TP, backend, and launch arguments still need to be attached to this record for publication.

| C | Output tok/s off | Output tok/s on | Change | Request P95 change | TPOT P95 change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 130.97 | 157.04 | +19.91% | −16.62% | −16.78% |
| 2 | 249.73 | 288.47 | +15.51% | −13.40% | −13.60% |
| 4 | 460.91 | 531.57 | +15.33% | −12.44% | −13.60% |
| 8 | 795.94 | 898.66 | +12.91% | −11.10% | −11.75% |
| 16 | 1235.29 | 1353.37 | +9.56% | −7.87% | −8.97% |
| 32 | 1726.99 | 1809.38 | +4.77% | −4.60% | −4.80% |

TTFT P95 changed by −0.79% to +1.42%. Changes are computed relative to SwiftHead off from the printed values.

The [follow-up after enabling target-head graphs by default](data/serve-head-graph-followup.csv) completed 504 requests without errors. Relative to the earlier SwiftHead ON results, output throughput rose by 0.21–0.56% and TPOT P95 fell by 0.01–0.02 ms. At C=32, output throughput changed from 1,809.38 to 1,819.58 tok/s. Each table reports one run per setting. Attributing the difference to the target-head graph requires a matched comparison with recorded graph usage.

The [TP2 server comparison](data/serve-tp2-on-off-1024.csv) recorded throughput gains of 14.57%, 13.39%, 12.15%, 11.04%, 9.37%, and 7.41% at C=1, 2, 4, 8, 16, and 32 respectively. Both settings completed 504 requests. The launch arguments and backend used for this run still need to be attached to the record.

After switching the serving defaults to Unified, the [TP2 follow-up](data/serve-tp2-unified-followup.csv) completed 504 requests without errors. Output throughput rose by 0.35–1.42% over the previous SwiftHead ON run and by 8.94–14.97% over the supplied SwiftHead OFF baseline. At C=32 the previous ON and follow-up values were 2,598.12 and 2,635.01 tok/s respectively, and TPOT P95 fell from 12.04 to 11.94 ms. The OFF values match the previous table. Each setting has one reported run, and per-shape backend selections are unavailable for this follow-up.

The earlier [TP2 EAGLE3 benchmark](data/archived-eagle3-throughput.csv) accelerated both target and draft with `unified`, tuned selectors, and 128 output tokens. The current server preset uses the same target and draft backend, selector, and refiner settings. To compare it with the previous server preset under the same TP2 workload, use `SWIFTHEAD_COARSE_BACKEND=packed SWIFTHEAD_SELECTOR=individual SWIFTHEAD_REFINER=warp4` for the Packed target run and check the startup routes for both runs.

The [TP2 EAGLE3 server comparison](data/serve-tp2-eagle3-on-off-1024.csv) used 1,024 input and 1,024 output tokens. With EAGLE3 enabled on both sides, enabling SwiftHead increased output throughput by 8.64–12.99% and reduced TPOT P95 by 7.19–12.09%. Each setting completed 504 requests without errors in one reported run. At C=32, the EAGLE3 run with SwiftHead delivered 2,542.92 tok/s, 3.49% below the reported SwiftHead autoregressive run at the same concurrency. That comparison uses separate runs, and no acceptance or route counts were supplied for the EAGLE3 run.
