# SwiftHead research guide

This guide preserves research workflows and historical experiment notes. For current results and the supported serving configuration, see the [technical report](docs/technical-report.md) and [plugin guide](docs/vllm-plugin.md).

## vLLM plugin

Run `USE_SWIFTHEAD=1 vllm serve MODEL --dtype half` to opt in to approximate greedy decoding with a supported FP16 Qwen3 output head on vLLM 0.34.0. The plugin supplies the Unified serving preset directly and requires a compatible Humming installation with that preset. See the [serving guide](docs/vllm-plugin.md) for target and draft settings, Compose commands, and the GPU smoke test.

**Flat source layout:** `pyproject.toml`, `__init__.py`, `head.py`, `benchmarks/`, `kernels/` and `scripts/` live in the same project root. Install with `python3 -m pip install --no-deps --no-build-isolation -e .` to register the `swifthead` package and vLLM entry points, even when the root is mounted at `/workspace`. Do not retain a nested `swifthead/` from an older release. Future overlay archives use paths such as `swifthead/benchmarks/evaluate.py`, so both full and overlay archives are extracted from the parent of this project directory.


**Approximate low-bit language-model head + compact sampler, with fixed-budget FP16 candidate refinement.**

Research preview. SwiftHead is the speed-oriented extraction of the original humming_lmhead experiments, separate from the INT5 certified/LightHead line. It does not guarantee candidate containment, exact logits, identical sampling, or improved end-to-end throughput.

This complete source bundle can be extracted into a fresh directory without applying overlays. See [BUNDLE.md](BUNDLE.md) for the integration order and validation results. For the full official FlashHead comparison on the same checkpoint, start with [OFFICIAL_COMPARISON.md](OFFICIAL_COMPARISON.md).

## Methods

| Mode | Coarse projection | Status |
| --- | --- | --- |
| 1.25-bit (primary) | 75% 1-bit + 25% 2-bit channels, dual-axis scales; CUDA POPC or packed/direct FP16 MMA | Original v064/v065; v142 comparison |
| 1-bit / 2-bit | Dual-axis bitplanes; POPC or MMA | Original v059/v060/v062 quantization paths |
| 1.125-bit | 87.5% 1-bit + 12.5% 2-bit channels; same CUDA POPC/MMA | v0.4 extension |
| 1.5-bit | 50% 1-bit + 50% 2-bit channels; same CUDA POPC/MMA | v0.4 extension |
| 3-bit | Three packed planes, eight odd signed levels; POPC/LUT/MMA | Experimental, GPU validation pending |
| Groupwise 1-bit / 2-bit | GEMV, groupwise GEMV, GEMM | Additional original v056 path, Python API |
| Native INT4 | Optional Humming W4A16; FP16 candidate refinement | Extracted from v046; separate benchmark baseline |
| FlashHead comparison | Balanced spherical clustering + centroid selection + FP16 sparse logits | Original v140/v142 adapter; separately acquired upstream kernel only |

The default mixed mode selects channels by reconstruction residual of a weight-only binary fit. Each partition is independently fitted to `W ≈ row_scale × signed_bitplanes × column_scale`. A fixed budget of candidate tokens is selected from approximate logits, then rescored against the retained FP16 weight. The primary `sample()` API discards unselected logits and passes compact FP16 candidate values and token IDs directly to a sampler. The old `forward()` / `project()` dense-tail behavior is retained for ablations. The nominal bits/weight exclude scales, alignment, duplicate layout, and retained FP16 weights. This is a bandwidth-oriented approach, **not** a claim of 1.25-bit total resident memory.

### Supported widths (v0.4)

All mixed modes use the same residual-ranked channels and independent dual-axis 1/2-bit fits; no calibration data. For K=4096 the 2-bit channel counts are 0, 512, 1024, 2048 and 4096. No silent rounding is permitted. Both POPC and MMA are benchmarked for every width. MMA pads each partition independently to K128 and masks padded activation lanes; nominal bits refer to the unpadded POPC representation. The default API and dataset candidate budget is 2048 (set a smaller explicit budget for vocabularies below 2048). 3-bit is available with the new dual-axis three-plane geometry and separate CUDA extensions. Old assets with incompatible geometry remain unsupported; 4-bit SwiftHead remains retired. The optional external Humming INT4 comparator and FlashHead INT4 centroid option remain separate baselines, not SwiftHead modes. LUT supports the three-plane mode as well. Existing 1.25/2-bit assets are compatible. `compare_all.sh` now runs all six widths plus FlashHead, continues across failed subruns, and merges only when all have succeeded; use a fresh output root for 3-bit and norm comparisons. Use `--resume` with identical settings and the same OUT. For old SIMT results, run the new upstream-kernel comparison in a separate directory; do not reuse old FlashHead rows. Existing measurements were made with explicit routes, not the new automatic dispatch policy.

## Quick start (existing CUDA/vLLM environment)

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests -v
python -m swifthead.benchmarks.gpu_smoke --selectors individual
```

CUDA execution requires a CUDA-enabled PyTorch build, matching Triton, nvcc, C++ compiler and Ninja. The existing L40S / SM89 vLLM environment is the intended first validation platform. The CUDA kernels are JIT-built for the selected GPU architecture (MMA requires SM80+). Humming and FlashInfer are optional external dependencies for their specific modes; they must be compatible with the environment. CPU execution is a reference, not a fast path.

### Docker Compose

```bash
cp .env.example .env
# Set HF_CACHE_DIR in .env if the cache is not under the host user's $HOME.
# It must be the Hugging Face root (containing hub/), not hub/ itself.
docker compose up -d
docker compose exec swifthead bash
```

The entrypoint installs the editable package and missing dependencies before starting the command. The host Hugging Face cache is mounted directly at `/cache/huggingface` (`HF_HOME`), with `HF_HUB_CACHE=/cache/huggingface/hub`. Its complete directory tree (including blobs, refs and snapshots) is shared with the container; model weights are not copied, bundled or downloaded automatically. The host directory must already exist. Repository IDs resolve directly through the cached `refs/main` and `snapshots` directories, without `snapshot_download()`. Missing README.md or .gitattributes is allowed; the LM Head loader requires config.json and its actual weight shard. If refs/main is absent and multiple snapshots exist, provide an explicit snapshot path. After changing the cache path, run `docker compose up -d --force-recreate swifthead`. For private caches, use local credentials/environment without committing `.env`. The container image is configurable. A CUDA development toolkit is required if the image does not contain nvcc.

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
# Use the exact repo ID already in the host cache.
# A local snapshot path is also supported if explicitly mounted into the container.
python -c 'import os; from swifthead.assets import resolve_model; print(resolve_model(os.environ["MODEL"]))'
# If absent, populate the host cache separately (e.g. hf download "$MODEL" on the host).
python -m swifthead.assets --model "$MODEL" --bits 1.25 --out cache/mixed125.pt
```

Existing weight-only v065 assets can be reused; the checkpoint's FP16 weight SHA-256, geometry and bit partition are checked by the loader. The CLI expects an explicit unquantized `lm_head.weight` in local safetensors, FP16 reference, K divisible by 32 (1/2/3-bit), 256 (1.125-bit), 128 (1.25-bit), or 64 (1.5-bit), and an unpadded vocabulary for the comparison benchmark. Tied embedding-only checkpoints, quantized head tensors, BF16 reference and special logits transforms are outside the supported model geometry. The vLLM TP adapter fits its own rank-local layouts during model loading.

## Python API

```python
import torch
from swifthead import SwiftHead
from swifthead.assets import load_model, load_asset

w, meta = load_model('JunHowie/Qwen3-8B-GPTQ-Int4', 'cuda')
head = SwiftHead(w, bits=1.25)
x = torch.randn(1, w.shape[1], device=w.device, dtype=torch.float16)
with torch.inference_mode():
    token_ids = head.sample(x, candidates=2048, top_k=20, top_p=.95,
                            temperature=.6, selector='individual')  # [M]
    values, candidate_ids = head.candidates(x, 2048)  # [M, C] each
    # Optional old head-only ablation:
    logits, candidate_ids = head.project(x, 2048, tail='approximate')
# Optional: head = load_asset(w, meta, 'cache/mixed125.pt')
```

`route='auto'` is a convenience policy, not hardware-autotuned: POPC for M=1–2, FP16 MMA for M>=3 (all supported widths). Explicit route and tuning knobs are available; the benchmark tunes on training rows only. The `SwiftHead` object is built on the target device; avoid moving or casting the head independently from the original reference weight. This release includes an experimental vLLM V2 evaluation adapter (see below), not a production serving plugin.

## Compact sampler design

`hidden -> low-bit full-vocabulary coarse logits -> select C -> FP16 compact rescore -> compact top-k/top-p -> token IDs`.

The compact refiner retains the original FP32 accumulation and FP16 output, writing directly to candidate slots instead of vocabulary positions. The final sampler uses one Triton CTA per row for lists of up to 4096 entries: FP16-key sorting, top-k, FP32 softmax weights, top-p prefix cut and inverse-CDF selection. This is a new speed-first adaptation of the v120/v133 compact-buffer design, not a verbatim port of their certified Gumbel sampler. Larger lists use compact PyTorch top-k preselection when possible, or a Torch reference fallback. No INT5, interval calculation, mathematical candidate certificate, or certificate-triggered dense fallback. No full-vocabulary scatter after candidate selection. The coarse projection itself still writes full-vocabulary logits.

`uniform=` accepts explicit FP32 per-row uniforms in [0,1); omitting it generates randomness on the device. Candidate values must be finite and IDs unique, nonnegative and below 2**31. `temperature=0` or `top_k=1` performs greedy selection; `top_k=0` means no top-k filter **within the candidate set**. Omitted tokens have zero probability. Logit processors, penalties, native vLLM RNG equivalence, distributed sampling and production serving integration are not supplied; the restricted evaluation adapter bypasses unsupported requests. Tie behavior is stable within the fused sampler; initial torch/FlashInfer top-k boundary ties may differ. The old `project` API preserves the original approximate-tail algorithm; it is not the same sampling distribution as the new compact path.

## Three evaluation modes (v0.3)

**SwiftHead is calibration-free and training-free. No calibration dataset or activation samples are required for weight compression.** Weight fitting and FlashHead comparison clustering use only weights. Benchmark inputs are used for kernel dispatch latency selection and measurement, not weight fitting. A dataset is optional and used only for evaluation.

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
unset CAPTURE
# 1. Pure speed: random input tensors, no vLLM or dataset needed.
OUT=results/speed bash scripts/bench.sh speed --batch-sizes 1 2 4 8 16
# 2. Real decode head+sampler microbenchmark and local quality metrics.
OUT=results/prompts bash scripts/bench.sh prompts --batch-sizes 1 2 4 8 16
# 3. Task answer accuracy and measured vLLM throughput (experimental).
OUT=results/gsm8k bash scripts/bench.sh dataset --dataset gsm8k --limit 200 \
  --methods stock swifthead --bits 1 1.125 1.25 1.5 2 --batch-size 1 --max-tokens 512
```

`speed` automatically creates or reuses seeded synthetic inputs from the resolved model snapshot, loads only the checkpoint head, and skips untimed TV/JS calculations. Remaining rank checks are synthetic numerical diagnostics, **not model accuracy**. `prompts` automatically collects stock autoregressive decode hidden states using built-in multilingual prompts (no network dataset); initial prefill sampling rows are excluded. Both use the same matched dense/SwiftHead/FlashHead microbenchmark, fixed candidate sweeps and train/holdout dispatch tuning. Configure `ROWS`, `CAPTURE_SEED`, `DECODE_TOKENS`, `CHUNK_TOKENS` as shell environment variables; default 2048 rows, seed 42, 64 decode rows per prompt, max 512 prompt tokens. Repeated prompts can appear in both halves, so this is not a held-out task-generalization test. `CAPTURE` explicitly overrides auto-generation; unset it to use the defaults. Existing text/JSON prompt-logprob captures remain supported. Running `compare_all.sh` or `run.py` without a capture now defaults to synthetic speed-only. New settings/manifest keys mean v0.2 run directories cannot be resumed as v0.3; use a new OUT.

`dataset` loads the chosen public test split (GSM8K, MATH-500 or MMLU-Pro), deterministically selects rows with `--seed` (default 42), and generates fresh answers independently for every method. `--limit 0` evaluates the whole split; `--dataset-offline` requires a cached dataset, otherwise only dataset downloading may use the network; model resolution stays local. Greedy is default (`--temperature 0`); optional `--temperature .6 --top-k 20 --top-p .95` uses independent seeded sampling. Stock and approximate methods use the same input prompts, max tokens and batch size. All run in isolated processes; weight-only assets are reused. The former independent SIMT E2E method is retired. For full upstream FlashHead E2E use its published compatible model and native plugin, as described below. The adapter targets untied FP16 Qwen3 on vLLM 0.34.0 V2 with pipeline parallel size 1. `--batch-size` sets the offline batch size from 1 to 16. First-token prefill sampling and batches requesting penalties, structured outputs or logprobs use the stock path. The coverage gate defaults to 90% of decode logit rows (`--min-fast-coverage`), and zero fast rows fail. Both methods default to eager execution. `--allow-model-graph` allows graph execution for the model, with the SwiftHead projection still eager. The timed result includes request overhead and variable answer lengths.

### Tensor parallel and speculative decoding

Both flags are passed to stock vLLM and SwiftHead in the dataset comparison. This example uses a built-in n-gram drafter, which requires no separate draft model.

```bash
OUT=results/tp2_ngram bash scripts/bench.sh dataset --dataset gsm8k --limit 32 \
  --tensor-parallel-size 2 \
  --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4}'
```

- **TP.** Workers fit SwiftHead on their local FP16 vocabulary shards at startup. The candidate budget is per rank and is capped by the size of the smallest real vocabulary shard. Each rank uses global token IDs for its shortlist, then gathers the shortlists across ranks. Greedy non-speculative sampling communicates just each rank's winner. TP workers require vLLM's default non-batch-sharded sampler. Omit the optional full-vocabulary `asset` in a TP plugin configuration.
- **Speculative decoding.** SwiftHead supplies target scores for the draft positions and the bonus position. vLLM performs its standard rejection sampling and worker state updates. The dense verifier input is assembled from the gathered candidates, with omitted tokens masked to negative infinity. Acceptance is relative to the approximate SwiftHead distribution. This path requires vLLM's standard verifier and disables accelerated operation with adaptive verification. The draft method, checkpoint compatibility and draft TP options are set by vLLM, and draft generation uses the stock drafter.
- **Evaluation.** `routes.json` records per-worker counts. `verification_rows` counts target logit rows in steps with drafts, and `fast_verification_rows` identifies rows processed by SwiftHead. A speculative run fails the SwiftHead benchmark when it observes no accelerated draft verification. If n-gram yields no drafts, try repeated text or a compatible cached draft model. The TP and draft verification integration has CPU unit coverage and still needs execution and latency validation on CUDA GPUs.

For `vllm serve`, install the package and set `VLLM_PLUGINS=swifthead_live` and `SWIFTHEAD_LIVE_CONFIG` to an absolute JSON config path accessible by all GPU workers. Pass the TP and speculative flags to the server, using a model and drafter supported by vLLM. An example SwiftHead configuration for greedy requests is:

```json
{
  "method": "swifthead",
  "bits": 1.25,
  "candidates": 2048,
  "temperature": 0,
  "top_k": 20,
  "top_p": 0.95,
  "selector": "individual",
  "refiner": "warp4"
}
```

The fast path accepts requests matching the configured temperature. For stochastic requests it also requires matching top-k/top-p values and an explicit seed. For models with LoRA, pipeline parallelism, or an unsupported head, launch a stock vLLM worker without the SwiftHead plugin.

### Accelerate the standalone draft model

vLLM 0.34.0 defaults to greedy draft proposals independently of the target's sampling settings. Use `swifthead-draft` to accelerate the drafter with stock target logits and standard vLLM rejection sampling. Use `swifthead-both` to also enable the approximate target path. The stock method uses the same draft model and speculation settings for comparison.

```bash
MODEL=Qwen/Qwen3-8B OUT=results/swifthead_draft \
  bash scripts/bench.sh dataset --methods stock swifthead-draft --limit 32 \
  --draft-bits 1.25 --draft-candidates 256 \
  --speculative-config '{"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":3,"draft_sample_method":"greedy","use_local_argmax_reduction":true}'
```

Both checkpoints must be locally available for the benchmark. The example keeps vLLM eager on both sides of the comparison. The draft path uses the loaded Qwen3 LM head in FP16, including tied input embeddings. It approximates the projection, rescores the candidate rows in FP16, and returns token IDs directly. A sharded draft communicates one score/token pair per request and rank. When `swifthead-draft` is selected, changes to proposals can affect acceptance and throughput while the target verifier continues to determine the output distribution. This revision requires standard rejection sampling and an eager vLLM configuration. It targets independent draft models with greedy proposals.

The evaluator records `draft_head_fast_rows` and `draft_head_coverage` for draft acceleration. `summary.json` and `accuracy.csv` also record vLLM's measured proposed and accepted token counts, acceptance rate and mean acceptance length for the speculative comparison, with warmup removed.

For online serving, use the plugin environment variables above, pass `--dtype float16 --enforce-eager` and the same `--speculative-config` to vLLM, and set the SwiftHead JSON file to `{"method":"swifthead-draft","draft_bits":1.25,"draft_candidates":256}`. To use both accelerated heads, use the target configuration above, set `method` to `swifthead-both`, and add the two draft settings.

Scores are simple normalized exact match (numeric/fraction normalization, last explicit answer marker or multiple-choice letter), not official lm-eval or symbolic math equivalence. Report unparsed answers, full generated responses, paired stock/approximate correctness counts, accuracy delta and output token throughput. For MATH-500 use a larger output budget when necessary. See `accuracy.csv`, `manifest.json`, per-method `responses.json`, `answers.csv`, `routes.json`, `warmup.json`, `summary.json`, and `errors.json`. The adapter is source-checked against the original v120 V2 ABI but GPU/live behavior is not verified in the development environment. It fails explicitly on unsupported runner API or no compact coverage rather than silently reporting stock results.

## Benchmark against FlashHead

### 1. Obtain identical hidden states

Existing v076 capture and v088 hidden-only capture directories are accepted. Otherwise capture real stock vLLM head inputs with a local UTF-8 text file or a JSON array of texts. Use representative held-out multilingual material for quality assessment.

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export CAPTURE=captures/real
python -m swifthead.benchmarks.capture --model "$MODEL" --out "$CAPTURE" \
  --texts corpus.txt --rows 2048 --chunk-tokens 512
```

The optional capture hook is adapted from v088 and is not yet tested against a live vLLM in this release. It checks actual runtime weight identity and request row counts. For smoke testing only:

```bash
python -m swifthead.benchmarks.capture --model "$MODEL" --out captures/synthetic --synthetic --rows 2048
```

Synthetic activations do not support claims about real model quality.

### 2. Compare all bit widths

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
export CAPTURE=captures/real
export OUT=results/all_bits
bash scripts/compare_all.sh --batch-sizes 1 2 4 8 16 \
  --candidates 128 256 512 1024 2048 --flash-probes 64 128 256 512 \
  --selectors individual --flash-precisions fp16 --flash-backends official \
  --operation sample --sampling 0.6:20:0.95
python -m swifthead.benchmarks.report "$OUT"
```

The default comparison requires the upstream sparse-logits kernel and never falls back to SIMT. It still uses our clustering, deterministic centroid top-k selection and common sampler: **not the full official algorithm or plugin**. Review the upstream license and obtain any required permissions first. Clone a reviewed revision before running the comparisons:

```bash
# Replace <commit> with a reviewed upstream commit hash, or omit to clone the default branch.
bash scripts/fetch_flashhead.sh <commit>
python -m swifthead.benchmarks.run --model "$MODEL" --capture "$CAPTURE" \
  --bits 1.25 --mixed-asset cache/mixed125.pt --out results/mixed_vs_flash \
  --batch-sizes 1 2 4 8 16 --methods mixed flashhead \
  --flash-backends official --flash-precisions fp16 int4 \
  --selectors individual flash
python -m swifthead.benchmarks.report results/mixed_vs_flash
```

`int4` centroid mode requires Humming; FlashInfer is required for `--selectors flash`. FP16 candidate weights are used in both FlashHead centroid precision modes. FP16 centroids are the default; the optional INT4 centroid comparator is not the official centroid implementation. `--methods native_int4` benchmarks the Humming approximate INT4 head separately. Use a new output directory if changing settings, or `--resume` with identical settings. Explicit fixed bit budgets are not inferred from test accuracy.

### Protocol and output

* Default batch sizes M=1,2,4,8,16; M=1 and larger-batch routes are distinguished. Chronologically disjoint tuning/holdout rows; reconstructed batches, not independent live concurrency measurements.
* One subprocess per M and family/precision; default `--operation sample` graph replay includes coarse projection, candidate selection, compact FP16 rescoring and actual token sampling. FlashHead uses the same sampler; the reference is dense FP16 + top-k + the same sampler. Explicit shared uniform inputs are seeded and updated outside timing; RNG generation and input copies are excluded. Timings alternate order, CUDA events, no cache eviction. Use `--operation head` for the original v142-style dense-tail Head + Top-k ablation.
* Fixed probe/candidate sweeps; tune coarse configuration, selector and refiner using training latency only. Holdout frontier is descriptive, not a tuned winner.
* Untimed Top-1 match, Top-k recall, candidate recall, selected-row error, TV, JS, retained reference support mass; sampled-token agreement under shared uniforms and support-miss diagnostics. One `--sampling T:K:P` spec per sampled run; head-only mode accepts multiple untimed specs. No RNG equivalence or mathematical guarantees.
* Outputs: `comparison.csv`, `quality.csv`, `pareto.csv`, `train.csv`, `coarse_train.csv`, per-worker `steps.csv`, `settings.json`, `manifest.json`, `errors.json`. Report incomplete runs. Combined report includes latency/quality across all bit widths. For full categorical sampling run a separate `--sampling 1:0:1` comparison and use report `--temperature 1 --top-k 0 --top-p 1`.
* This is **Head + Sampler** microbenchmark latency by default, not vLLM E2E tokens/s, PPL, task accuracy or memory-capacity improvement. Use the separate dataset mode for task accuracy. For official kernel comparison, the M>1 path uses the v140 batched adapter; it is not the unmodified upstream high-level serving API.

## Provenance and release status

See [source provenance](PROVENANCE.md) and [historical validation](VALIDATION.md).

### Full upstream E2E versus kernel-only comparison

The same-checkpoint command `bash scripts/compare_flashhead_official.sh` uses the upstream sparse kernel, independent clustering and common sampler. It writes a separate output (default `results/flashhead_upstream_kernel`) and records the upstream commit and kernel SHA. Do not describe it as the official FlashHead E2E result. For the full official plugin, install the separately licensed upstream package and use a compatible model with its matching official clustering cache; compare `FLASHHEAD_ENABLED=0` and `FLASHHEAD_ENABLED=1` in separate processes with otherwise identical settings. No official Qwen3-8B GPTQ clustering asset was verified, so the full plugin comparison on that checkpoint is not provided. Never substitute an asset from a different weight matrix. See https://github.com/embedl/flash-head for supported models and instructions.

## Matched official FlashHead checkpoint

See [OFFICIAL_COMPARISON.md](OFFICIAL_COMPARISON.md) for the full upstream-plugin, same-checkpoint greedy E2E comparison. It is distinct from the upstream-kernel-only comparison.
