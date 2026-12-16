# Compact greedy verifier and live profiling (v8)

Apply on top of `v8_speedfirst_refiner_overlay`. No model or packed weights
change. Existing dense verification and all experimental refiners remain.

`COMPACT_GREEDY=off` (default) preserves the previous verifier. `on` uses
compact target argmax, prefix verification, and vLLM's existing count update
on eligible TP1 V2 standalone draft_model standard greedy decode. `audit`
additionally invokes the old dense verifier on **identical** shortlists and
checks emitted token IDs and sampled/rejected counts; unused suffixes are not
compared. This is a diagnostic of verifier semantics, not proof of native
full-vocabulary generation equality. Run audit before on. Unsupported
requests, non-greedy, no-draft steps and failed policy/geometry checks use
previous paths. No new batch size ceiling. Ties use smallest global token ID.
The argmax assumes valid finite scores or -inf masks; NaN behavior is not a
native-equivalence guarantee. GPU compilation and upstream runtime integration
must be checked on the user's GPU.

`PROFILE_LIVE=1` enables actual CUDA stream event spans on the worker, keeping
head graph replay. `PROFILE_HEAD_STAGES=1` additionally measures target
coarse, selection and refinement individually by running the selected
configuration eagerly with the original padded capacity; model/draft graphs
are unchanged. It implies PROFILE_LIVE and requires TARGET_HEAD_GRAPH=1.
Stock profiles model/sampler spans but has no SwiftHead per-stage spans.
The draft proposal span includes the draft model and its captured head;
no individual draft-head graph kernel times are claimed. Events are not
inserted into captured graphs. Drain synchronizes outside llm.generate;
profile runs are not clean throughput measurements. Spans include launch
and stream gaps and may nest; do not sum parent and child timings.

`python3 scripts/report_live_profile.py RESULTS_ROOT [--phase all]` prints
mean, p50, p95, total CUDA span, and mean host launch time per phase and rank.
`summary.json` and `routes.json` report compact/dense/audit rows separately.
`compact_verify_rows / fast_verification_rows` describes compact verifier
coverage among accelerated verification rows, not approximation quality.
Use separate output directories for off, audit, on and profile modes.
