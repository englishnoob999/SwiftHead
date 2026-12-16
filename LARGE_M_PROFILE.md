# Exact low-M graph sizes and large-M diagnostic

Overlay for v8 persistent graph, preserving earlier padding protection and evaluation paths.

- Request graph capacity: all 1..min(max_batch,32), then 64,128,... and the exact configured maximum if it is not already present. Applies to graph-enabled evaluate invocations; prefill sizes use the existing persistent plan (128,256,512,1024). Draft prewarm uses the same request capacities, not exhaustive large batches.
- Independent Target Head graph capacity: all 1..32, then powers of two up to actual configured maximum logit rows, including a non-power-of-two maximum. For three speculative tokens, the configured maximum is 4*max_batch. Decode graph capacity counts requests; head capacity counts logits. The existing GPU padding guard and replay checks are unchanged. More captured shapes cost startup time and graph memory; actual vLLM capture can depend on backend and engine capacity.
- `profile_large_m.py` loads only checkpoint weights once, uses the same SwiftHead fit by default, and measures native FP16 PyTorch linear, coarse projection, selector, compact refiner, full compact head, and native/compact greedy top1. Uses independent fixed-input graph replay (or eager). Does not measure vLLM verification, scheduling, input staging, padding, actual DRAM bytes, or accuracy. Stage spans are not additive. Default activations are seeded synthetic normal, optional `--hidden` accepts tensor/dict. Tied Qwen draft reads model.embed_tokens.weight. No new CUDA kernels. Optional `--sweep` tests existing rp=2/4/8, warp8 refiner and an 8-warp coarse config; records candidate equality relative to the default on the tested input; does not select a live config or promise equivalence. Logical byte estimates ignore cache, padding and metadata. CSV is updated per configuration; manifest marks completion.

Example:

```bash
python3 -m swifthead.benchmarks.profile_large_m \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --bits 2 --candidates 512 \
  --m 1 8 16 32 64 128 256 512 1024 --selector individual \
  --mode graph --sweep --out results/v8_large_m_target
```

For Qwen/Qwen3-0.6B use --bits 1 --candidates 128. Existing CUDA build and HF local cache required. CPU tests do not establish GPU graph compatibility or performance.
