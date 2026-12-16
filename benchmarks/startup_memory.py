"""Startup-only allocator diagnostics and release of unused CUDA cache."""
import gc
import json
import os
import torch


def release_startup_cache(device, stage):
    """Never free live tensors or retained runtime graphs; never call in capture."""
    device = torch.device(device)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('startup cache release inside CUDA Graph capture')
        torch.cuda.synchronize(device)
        def snapshot():
            free, total = torch.cuda.mem_get_info(device)
            return dict(free=free, total=total,
                        allocated=torch.cuda.memory_allocated(device),
                        reserved=torch.cuda.memory_reserved(device))
        before = snapshot()
        gc.collect()
        torch.cuda.empty_cache()
        after = snapshot()
    record = dict(stage=stage, pid=os.getpid(), device=str(device),
                  before=before, after=after)
    print('[swifthead startup memory] '+json.dumps(record), flush=True)
    # At the actual startup boundary, identify allocations outside this worker.
    from .worker_lifecycle import gpu_snapshot
    record['gpu_processes'] = gpu_snapshot(stage)
    return record


def trim_tuning_cache(device,stage):
    """Only after tuning or capture, outside hot path. No live graph is freed.
    Print cheap allocator diagnostics without spawning nvidia-smi per shape.
    """
    device=torch.device(device)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('tuning cache release inside CUDA Graph capture')
        torch.cuda.synchronize(device)
        before=torch.cuda.memory_reserved(device)
        gc.collect()
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info(device)
        record=dict(stage=stage,allocated=torch.cuda.memory_allocated(device),
                    reserved_before=before,reserved=torch.cuda.memory_reserved(device),free=free,total=total)
    print('[swifthead tune memory] '+json.dumps(record),flush=True)
    return record
