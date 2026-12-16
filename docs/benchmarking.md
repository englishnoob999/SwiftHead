# Benchmark SwiftHead

Use separate server processes for SwiftHead ON and OFF. Keep both arms on the same GPUs with the same checkpoint, TP size, vLLM arguments, requests, and warmup. Record output throughput, request latency, TTFT, TPOT, and errors. For EAGLE3, keep the draft checkpoint and speculative token count fixed and record acceptance when available.

## Checkpoints

The in-process reference runs used the revisions below. The commands also accept local snapshot paths. Populate the Hugging Face cache on the Docker host if using Compose.

```bash
hf download JunHowie/Qwen3-8B-GPTQ-Int4 \
  --revision f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3
hf download RedHatAI/Qwen3-8B-speculator.eagle3 \
  --revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4
```

Use vLLM 0.34.0, CUDA, and compatible Humming for Unified. See the [serving guide](vllm-plugin.md) for the plugin and cache setup. [Target checkpoint](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int4) · [EAGLE3 checkpoint](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3)

## HTTP serving

The function below starts a paired server configuration inside the Compose container or an installed Linux vLLM environment. Use `serve_case 0 2 eagle3` for the baseline and `serve_case 1 2 eagle3` for SwiftHead. For ordinary decoding use `ar`, and for one GPU use `1` in place of `2`. Stop one server before starting the other. Set `SERVE_HOST=0.0.0.0` inside Compose to use the published host port.

```bash
HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
TARGET="$HF_HUB_CACHE/models--JunHowie--Qwen3-8B-GPTQ-Int4/snapshots/f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3"
DRAFT="$HF_HUB_CACHE/models--RedHatAI--Qwen3-8B-speculator.eagle3/snapshots/08610ffa01dd9f16731fe8f627b85905b6aa51c4"
unset SWIFTHEAD_LIVE_CONFIG

serve_case() {
  local enabled="$1" tp="$2" decode="$3"
  local devices=0 mode=target head_rows=32 spec
  local args=("$TARGET" --dtype half --tensor-parallel-size "$tp"
    --disable-batch-sharded-sampling --disable-prefix-caching
    --max-model-len 4096 --max-num-seqs 32 --gpu-memory-utilization 0.8
    --seed 42 --served-model-name swifthead --host "${SERVE_HOST:-127.0.0.1}" --port 8000)

  if [[ "$tp" == 2 ]]; then
    devices=0,1
    args+=(--distributed-executor-backend mp)
  fi
  if [[ "$decode" == eagle3 ]]; then
    mode=both
    head_rows=128
    spec=$(python3 - "$DRAFT" "$tp" <<'PY'
import json
import sys

print(json.dumps({
    "method": "eagle3",
    "model": sys.argv[1],
    "draft_tensor_parallel_size": int(sys.argv[2]),
    "num_speculative_tokens": 3,
    "draft_sample_method": "greedy",
    "rejection_sample_method": "standard",
    "use_local_argmax_reduction": False,
}))
PY
    ) || return
    args+=(--speculative-config "$spec")
  fi

  CUDA_VISIBLE_DEVICES="$devices" USE_SWIFTHEAD="$enabled" \
    SWIFTHEAD_MODE="$mode" SWIFTHEAD_MAX_HEAD_ROWS="$head_rows" \
    vllm serve "${args[@]}"
}

serve_case 0 2 eagle3
# Run the client sweep, stop the server, then start SwiftHead.
# serve_case 1 2 eagle3
```

The following public client recipe uses synthetic prompts with the same configured lengths and concurrency points as the report. The published HTTP results came from previously reported runs and their original request trace was unavailable. Run this from a second shell with a vLLM 0.34.0 client. Set `TARGET` to the same tokenizer snapshot visible to the client and replace `RUN_LABEL` for each arm. The command writes aggregate JSON to `results/serve/`.

```bash
RUN_LABEL=tp2-eagle3-off
mkdir -p results/serve
for c in 1 2 4 8 16 32; do
  vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions --model swifthead --tokenizer "$TARGET" \
    --dataset-name random --random-input-len 1024 --random-output-len 1024 \
    --random-range-ratio 0 --temperature 0 --ignore-eos --seed 42 \
    --num-warmups 2 --num-prompts "$((8 * c))" --max-concurrency "$c" \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 95 \
    --save-result --result-dir results/serve --result-filename "$RUN_LABEL-c$c.json"
done
```

Verify that both arms complete all requests and report the requested generation length. Record the GPU model and topology, driver, container digest, model revisions, PyTorch/CUDA/Triton versions, Humming revision, graph settings, environment overrides, and selected routes with the results. [vLLM serving CLI](https://docs.vllm.ai/en/v0.34.0/cli/serve/) · [vLLM benchmark client](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/)

## In-process EAGLE3 and head microbenchmarks

Use the original benchmark harness for the 128-output-token protocol. Run from the repository root in the GPU environment with `TARGET` and `DRAFT` set as above. The harness launches stock and SwiftHead with the same EAGLE3 configuration. `CUDA_VISIBLE_DEVICES` must expose both GPUs for TP2.

```bash
CUDA_VISIBLE_DEVICES=0,1 MODEL="$TARGET" DRAFT_MODEL="$DRAFT" \
  TP=2 DRAFT_TP=2 SPEC_METHOD=eagle3 \
  QUICK=1 PERSISTENT=1 MODEL_GRAPH=1 TARGET_HEAD_GRAPH=1 MAX_TOKENS=128 \
  TARGET_BITS=2 DRAFT_BITS=2 TARGET_CANDIDATES=128 DRAFT_CANDIDATES=128 \
  TARGET_COARSE_BACKEND=unified DRAFT_COARSE_BACKEND=unified \
  SELECTOR=tune DRAFT_SELECTOR=tune REFINER=auto DRAFT_REFINER=warp4 \
  AUTOTUNE=0 COMPACT_GREEDY=on \
  SPEC_METHODS='stock swifthead-both' BATCHES='1 2 4 8 16 32 64 128 256' \
  OUT=results/tp2-eagle3 bash scripts/bench_speculative.sh
```

The Humming epilogue profiler compares coarse, selection, and refined head latency. Use the repository's selector report to summarize the generated files.

```bash
CUDA_VISIBLE_DEVICES=0 python -m swifthead.benchmarks.profile_humming_epilogue \
  --model "$TARGET" --bits 2 --candidates 128 \
  --m 1 16 32 64 128 256 512 1024 --width 32 64 --local 1 2 4 \
  --mode graph --out results/humming-target
python scripts/report_selector.py results/humming-target --all
```

The [technical report](technical-report.md) documents which results are directly comparable. The [research guide](../RESEARCH.md) describes candidate-recall evaluation, bit-width sweeps, and task scoring.
