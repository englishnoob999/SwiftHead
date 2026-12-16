# SwiftHead v4 — mixed-bit fast runtime overlay

This flat-layout full release already includes the runtime, string-based RPC repair and live profiler. Future flat-layout overlays use the same `swifthead/` top-level directory as the full archive; extract them from the parent directory of the project. Old nested-layout overlays are not compatible without path adjustment.

Changes are opt-in: `--head-graph` and `--head-autotune`. Existing 1/1.125/1.25/1.5/2-bit assets and defaults are unchanged. The warp JIT extension is now v4 and rebuilds on first use. The new `pop_reuse_shared` / `pop_reuse_global` kernels reuse activation bitplanes across two or four output rows per warp. Autotune compares candidates and FP16 rescored values on two warmup inputs (x and -x); this is a spot-check, not a proof of equivalence for every input or agreement with stock FP16. It selects by eager head latency, not by graph latency. `--head-graph` captures local head work, not the transformer, TP communication, verifier, or stochastic RNG. For TP1 greedy non-spec and TP1 greedy draft it also captures greedy reduction; target stages hidden rows directly into static graph input. Unseen shapes use eager SwiftHead after warmup. No tuning/capture in timed evaluation; warmup is extended to all ordinary batch sizes. Speculative verification shapes are observed during warmup only. Graph pools consume additional GPU memory after vLLM initialization; keep headroom. No persistent tuning cache yet.

## Same-model paired runs

```bash
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
COMMON=(--dataset gsm8k --limit 32 --max-tokens 1024 --max-model-len 4096 --methods stock swifthead --bits 1.25 --candidates 256 --batch-size 1 --temperature 0 --disable-thinking)
OUT=results/fast_runtime/base bash scripts/bench.sh dataset "${COMMON[@]}"
OUT=results/fast_runtime/graph bash scripts/bench.sh dataset "${COMMON[@]}" --head-graph
OUT=results/fast_runtime/tuned_graph bash scripts/bench.sh dataset "${COMMON[@]}" --head-graph --head-autotune
```

Use the actual prior model, candidates, prompt settings and seed for fair comparison. `--disable-thinking` affects both stock and SwiftHead; omit it if reproducing a prior thinking-mode run. Use fresh result directories. Read `accuracy.csv`, `swifthead_1.25/warmup.json`, `swifthead_1.25/routes.json` and `summary.json`. Runtime timings are per worker/shape in `info.target_runtime` and `info.draft_runtime`. `dense_torch_us` measures FP16 `torch.nn.functional.linear`, not native vLLM sampler. Stage timings include launch overhead and are independently measured, not additive. `target_graph_coverage` / `draft_graph_coverage` distinguish graph use from SwiftHead coverage.

GPU validation before E2E:

```bash
python3 -m unittest discover -s tests -p test_live_runtime.py -v
```

CPU tests and compileall passed in a CPU-only environment. CUDA compilation and GPU replay were not tested here. No measured speedup or new accuracy result is claimed. The optional graph path rejects FlashInfer selector and simultaneous model CUDA Graph mode. A graph capture or qualification failure is explicit, not silently hidden.
