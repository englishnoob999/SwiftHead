# Automatic selector routing

Dataset/live evaluation defaults to `--selector auto`. The actual device of each target/draft worker is used at model load, not the frontend device. `auto` prefers FlashInfer's `top_k` when importable, except on SM12x, architectures below SM80, CPU, or when independent `--head-graph` is enabled. Those cases use the existing PyTorch `individual` selector. SM12x is conservatively excluded based on the reported SM120 failure; this is not a verified upstream support matrix. Other architectures are not certified by this policy. Explicit `--selector flash`, `individual`, and `radix` keep their existing semantics; execution errors are not swallowed or retried. The benchmark `run --selectors` defaults remain unchanged for reproducibility.

Inspect `info.target_selector`, `info.draft_selector` and the associated `*_selector_sm` fields in the accelerated method's `warmup.json`; per-shape runtime records also include `selector`. For TP inspect each worker's info.

No CUDA source or quantization algorithm was modified. CPU tests passed (70 passed, one GPU-only test skipped). No GPU execution was tested locally.
