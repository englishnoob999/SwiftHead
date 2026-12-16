# v8 refinement auto + candidate budget experiments

Apply over `swifthead_v8_refinement_overlay`. No previous experimental refiner removed.

## Live opt-in

`REFINER=auto` and/or `DRAFT_REFINER=auto` (CLI `--refiner auto`,
`--draft-refiner auto`) activate per-physical-M refinement tuning. Existing
`warp4` defaults are unchanged, draft bits default to 2 from the prior overlay.
The hybrid first chooses its coarse backend with warp4, then tests warp4,
warp8, sorted4 and sorted8 on that backend. The candidate IDs are fixed for
bitwise comparison on two probes; the timing is the entire projection path
(including greedy reduction for draft). The 2% improvement threshold guards
against negligible timing noise. This is not an exhaustive Cartesian tune.
Unprepared shapes fall back to warp4. No tuning inside graph capture/replay.
The existing M<=32 capture policy, padded graph capacity and guard are intact.
`tiled` and Tensor Core methods remain explicit options, not auto candidates.
Bit matching the warp4 reference is not a guarantee of dense native equality.

## Head-only profiles

```sh
export MODEL=JunHowie/Qwen3-8B-GPTQ-Int4
python3 -m swifthead.benchmarks.profile_hybrid --model "$MODEL" --bits 2 \
 --candidates 512 --m 1 8 16 32 64 128 256 512 1024 --backend auto \
 --refiner auto --selector individual --mode graph --out results/v8_refiner_auto
python3 -m swifthead.benchmarks.profile_cascade --model "$MODEL" --bits 2 \
 --initial 512 --k 32 64 128 256 512 --m 1 32 64 128 256 512 1024 \
 --coarse humming --refiners warp4 sorted4 --mode graph --out results/v8_cascade
python3 scripts/report_cascade.py results/v8_cascade
```
The cascade builds a symmetric per-vocab-row INT8 weight copy once. It reads
only selected rows, dots INT8 weights with original FP16 activations using FP32
arithmetic, applies row scales, selects final K, and computes the original FP16
candidate logits. `int8` uses original candidate order, `int8-sorted` globally
sorts candidate IDs before the INT8 dot. Sort and second top-k are timed. There
is no GPU gather of a dense [M,C,H] tensor. This is a research benchmark only,
not live inference. Extra INT8 weights occupy about N*H bytes plus 4*N bytes
of scales. A direct top-K baseline and the initial full K baseline are always
included. Independent stage timings are not additive. Use `--hidden` with
captured real FP16 states; default synthetic states only screen quality.
`top1cov` is native argmax containment, `recall20/100` are average candidate
coverage of native top-k, `full20/100` the fraction of rows with complete
containment. `greedy_match` measures final candidate argmax vs native argmax.
No guarantee for sampling distributions. `subset_of_initial` can be false for
direct smaller K at coarse ties; cascade always selects from initial IDs.
The INT8 reranker is not a Tensor Core path. GPU compilation and graph audit
require the target GPU. CPU-only tests cannot validate performance.
