# Matched upstream FlashHead comparison

The default checkpoint is `embedl/Qwen3-1.7B-FlashHead-W4A16`.
Accept the gated model terms on its Hugging Face page and the upstream package
license before downloading or running. In particular, check permission for
company or commercial use. No upstream code, model weights or clustering data
are distributed here.

In the existing bench container (or a separate compatible vLLM image):

```sh
# Authenticate using the account that accepted the model terms.
hf auth login
hf download embedl/Qwen3-1.7B-FlashHead-W4A16
bash scripts/install_official_flashhead.sh --accept-upstream-license
export OFFICIAL_MODEL=embedl/Qwen3-1.7B-FlashHead-W4A16
export OUT=results/official_smoke
bash scripts/compare_official_model.sh --mode speed --limit 2 --max-tokens 32 --bits 1.25
```

Use an exact cached snapshot path as `OFFICIAL_MODEL` for pinned revisions.
The existing HF cache bind mount is used; the benchmark itself is offline.
The installer accepts an optional upstream Git commit as its second argument,
installs only the upstream package with `--no-deps`, and records its VCS revision
via pip metadata. The model config, official clustering file hash, package
versions and prompt token hashes are recorded. Every method uses the *same*
checkpoint, tokenizer, quantized transformer, BF16 vLLM dtype, V1 Model Runner,
TP1, sequential batch size 1, eager execution, greedy sampling, no prefix cache.
The official plugin is disabled for Stock and SwiftHead but remains installed
for architecture registration. For FlashHead it is enabled as provided by Embedl
(no independent clusters, kernel or sampler). The model's default probes are
used; the actual observed probes are recorded. SwiftHead uses its own weight-only
fit (from the loaded LM Head) and FP16 internal calculations; BF16 input/weight
conversion is part of its implementation. The two heads need not have identical
numerical rounding. Weight fitting and initialization are not timed, and occur
once per isolated trial. This adapter does not persist its fitted assets.

The inspected upstream V1 integration calls `get_next_token` without sampling
parameters and dispatches only for single-row input. Do not present this as a
stochastic sampling comparison or batch-size sweep. This benchmark checks both
upstream hooks and measures an untimed fixed-length generation before and after
the timed run, requiring a fast call for every generated token on the audit
request. SwiftHead uses a separate experimental V1 adapter; it does not modify
the official FlashHead implementation. No timed audit monkey-patch to FlashHead
is active. Audits are not a count of every timed token. Actual generated text
may differ, and dataset evaluations have variable output lengths.

The upstream version inspected targets `LogitsProcessor._get_logits` and the
legacy V1 sampler. If the installed vLLM version lacks this API, all methods
must use a compatible release, not a mixture of runner versions. vLLM v0.14.0
has the inspected API, but GPU compatibility has not been verified here. Use a
separate container if necessary. `--enforce-eager` is intentionally fixed; this
is an eager comparison, not peak CUDA Graph performance. GPU execution and
access to the gated model have not been tested by the artifact author.

```sh
export OUT=results/official_speed
bash scripts/compare_official_model.sh --mode speed --limit 16 --max-tokens 256 \
  --bits 1 1.125 1.25 1.5 2 --candidates 2048 --repeats 3
export OUT=results/official_gsm8k
bash scripts/compare_official_model.sh --mode dataset --dataset gsm8k --limit 200 \
  --max-tokens 1024 --max-model-len 4096 --bits 1.25 --candidates 2048
cat "$OUT/comparison.csv"
```

`speed` uses built-in prompts, forces identical generation lengths, and includes
prefill and CPU overhead in wall time. `dataset` uses the existing simple
normalized exact-match scorer, allows EOS, and is not a substitute for the
official task evaluation protocol. TTFT/TPOT are reported only if the engine
provides appropriate request timestamps; empty fields do not mean zero latency.
Each trial saves output token IDs and request latencies. `comparison.csv`
contains output throughput, wall ms/output token, optional TTFT/TPOT, exact
sequence rate relative to Stock, accuracy (dataset mode) and route audit status.
Failures are recorded in `manifest.json` and per-trial `run.log`; they are never
reported as accelerated success. Output directories must be new.

References:
- https://github.com/embedl/flash-head
- https://huggingface.co/embedl/Qwen3-1.7B-FlashHead-W4A16
