# SwiftHead speed-first refiner tuning

Apply this overlay on top of v8_cascade_autorefine. `--refiner auto` (or
`REFINER=auto`) now considers warp4, warp8, tiled, sorted4, sorted8, and at
M>=128 tc16k128 / tc32. All previously available explicit methods remain.
Selection uses full-path timing including candidate selection and sorting.
A 2% improvement over warp4 is needed to switch. No warp4 bit-equality veto.
Invalid shape/dtype/device or nonfinite output is ineligible. Probe bit equality,
argmax match, top-20 recall (relative to warp4 on identical candidates) and
maximum absolute error are logged; they do not certify live quality. Coarse
backend selection and its existing candidate-quality policy are unchanged.
Graph-vs-eager qualification of the *same* chosen path remains enabled.
TC variants are skipped below M=128 in auto only to reduce startup overhead;
explicit methods are available at any supported M.

`QUICK=1` is a fixed-length greedy throughput screening, not task accuracy.
Sweep TARGET_CANDIDATES=64/128/256/512 with DRAFT_BITS=2 and
DRAFT_CANDIDATES=128. Keep stock controls for each run; compare acceptance,
throughput and downstream task quality separately. INT8 cascade remains an
experimental profile, not enabled in live inference.

CPU tests: 128 passed, 17 skipped, 24 subtests passed. CUDA not available here;
GPU compilation, graph behavior and actual chosen routes need live testing.
