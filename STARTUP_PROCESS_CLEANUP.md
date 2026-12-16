# v8 benchmark process lifecycle overlay

Apply on top of `swifthead_v8_startup_memory_overlay.tar.gz`. No kernel, graph size,
quality criterion, backend setting, or GPU utilization defaults are changed.

Each evaluation worker gets a separate Linux session/process group. The worker
explicitly shuts down the vLLM engine client when available. The parent waits
for the group to exit; if descendants remain it sends TERM and then KILL only
to that group. If live members persist it stops rather than launching the next
method. Zombies are ignored since they cannot own GPU memory. Processes which
create an independent session are not forcibly terminated. The diagnostic
nvidia-smi PID may be in the host PID namespace. No GPU process identified
solely by nvidia-smi is killed.

`worker_memory.json` in each method directory and `[swifthead worker memory]`
log lines report GPU memory and compute processes before/after each worker.
Additional snapshots appear at the previous startup-cache diagnostic stages.
The patch cannot reclaim CUDA allocations of unrelated or escaped processes and
does not reduce Humming's temporary INT32 weight conversion peak. The observed
OOM is not proven to be caused by a leftover stock process. Test with a fresh
output directory, first stock+both; isolate with `SPEC_METHODS=swifthead-both`
if needed. GPU-free tests do not verify actual vLLM shutdown or CUDA release.
