# Offline quantization objective search (v7)

- `--loss-p {2,3,4}`: p=2 retains the previous alternating least-squares path. p=3/4 use damped iteratively reweighted least squares (IRLS) with residual weights |e|^(p-2), and damping 1/(p-1). This is a heuristic alternating fit, not a guarantee of globally optimal or monotonically decreasing loss.
- `--importance rmsnorm --norm-q {0,1,2,3,4}`: normalized positive importance proportional to |gamma|^q (with a relative floor); q=0 disables norm weighting in fitting.
- `--alloc-q {0,1,2,3,4}`: independent norm exponent for the mixed-bit channel ranking. Default is norm-q. The ranking still uses squared residuals of the fitted 1-bit proxy; setting loss-p changes that proxy, not the residual-ranking power. To isolate allocation vs fitting, use p=2 and the four (q,a) combinations (0,0), (2,0), (0,2), (2,2).
- Defaults retain the v6 objective and layout. Assets and settings record all objective parameters, with distinct cache keys for non-default configurations. Old default assets remain usable.
- Scope: `swifthead.assets` and `swifthead.benchmarks.run` offline evaluation only. No changes to CUDA kernels, packed format or live vLLM quantization configuration.
- Use the same capture and holdout rows across conditions. For final selection use an independent capture not used for choosing p/q/a.
- `python3 scripts/report_objectives.py results/<root>/p*_q*_a*` reports per-row Top-k recall and tails for completed M=1 POP runs.
