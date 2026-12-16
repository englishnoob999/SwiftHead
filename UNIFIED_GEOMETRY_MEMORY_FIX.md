# Unified live epilogue: geometry-cache and startup-memory fix

Apply over `swifthead_v8_live_epilogue_unified_overlay.tar.gz` from the parent
of `swifthead/`. No change to SPEC_TOKENS, weights, numerical policy, or existing
research kernels.

## Root cause of 2000 != 4000

Humming KernelRuntime.__new__ caches instances by class name, device and
constructor arguments. The old CompactProjection used the class name
`CompactKernel` for all geometries. The geometry was a class attribute, not a
constructor argument. Thus W64/L2 could retrieve the earlier W32/L2 cubin if
other arguments were identical. For N=32000, the FP16 buffer widths are 2000
and 4000 respectively (each INT32 key occupies two FP16 elements).

Use a cached subclass per base class and geometry with a distinct name. Check
the actual generated source's geometry and verify that two different geometries
do not share a registered kernel ID. Bump isolation identity to live-epi-v2;
existing JIT/route cache entries are not reused. No cache deletion required.

## Geometry selection

By default, all six configurations are candidates: 32x1,64x1,32x2,64x2,32x4,64x4.
`SWIFTHEAD_EPILOGUE_GEOMETRIES` remains an optional override. Target and draft
may override it individually with `SWIFTHEAD_TARGET_EPILOGUE_GEOMETRIES` and
`SWIFTHEAD_DRAFT_EPILOGUE_GEOMETRIES`. `none` excludes compact in that role's
unified search; an explicit compact-only backend with no geometries is invalid.
Other candidates remain eligible. Synthetic quality is reported, not used as a
bit-match veto. Selection remains speed-first. The geometry list contributes
to the cache identity.

## Startup memory

The supplied trace is a shape mismatch, not a CUDA OOM traceback. The memory
changes are preventive, not an empirically validated cure for an unseen OOM.
For unified/compact target runtimes with graph buckets, prepare persistent
head graphs during model loading, before vLLM KV cache profiling/reservation.
Keep the runtime disarmed until the normal post-init RPC. Existing graphs
are retained and accounted for in the model memory delta, not allocated again
by the RPC. Other backends retain their existing preparation behavior.

Release unused allocator blocks and temporary graph pools after each unified
tuning shape and before persistent capture. No live graph or tensor is freed.
Release each dense audit reference before evaluating the next input. Log
allocated/reserved/free bytes at each tuning boundary. No batch cap, graph
bucket cap, or smaller speculative depth is introduced. If a genuine OOM
remains, retain its original stack plus the last `[swifthead tune memory]` line.
`GPU_MEMORY_UTILIZATION=0.65` can be used as a matched-control diagnostic for
KV reservation pressure, not a claimed fix for all OOMs.

CPU test suite: 159 passed, 22 skipped, 30 subtests passed. New tests reproduce
upstream name-keyed instance caching for all six geometries and check role
geometry overrides. Live GPU compilation, vLLM startup/capture and performance
still require actual SM89 validation.
