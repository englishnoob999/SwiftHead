"""Isolate benchmark methods and clean up only their own Linux process group.
GPU diagnostics use nvidia-smi without creating a CUDA context in the parent.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def gpu_snapshot(stage):
    commands = {
        'gpus': ['--query-gpu=index,uuid,memory.used,memory.free', '--format=csv,noheader,nounits'],
        'compute_apps': ['--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader,nounits'],
    }
    record = dict(stage=stage, pid=os.getpid())
    for key, args in commands.items():
        try:
            r = subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, timeout=5)
            record[key] = r.stdout.strip().splitlines() if r.returncode == 0 else {'error': r.stderr.strip(), 'returncode': r.returncode}
        except (OSError, subprocess.TimeoutExpired) as exc:
            record[key] = {'error': str(exc)}
    print('[swifthead worker memory] ' + json.dumps(record), flush=True)
    return record


def live_group_members(pgid):
    # Ignore zombies: they no longer hold GPU allocations. /proc stat comm may
    # contain spaces or parentheses, so parse from the final closing paren.
    members = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] not in ('Z', 'X') and int(fields[2]) == pgid:
                members.append(int(path.name))
        except (OSError, ValueError, IndexError):
            continue
    return sorted(members)


def wait_group(pgid, seconds):
    deadline = time.monotonic() + seconds
    while True:
        members = live_group_members(pgid)
        if not members or time.monotonic() >= deadline:
            return members
        time.sleep(0.1)


def cleanup_group(pgid):
    # Popen(start_new_session=True,env=env) assigns a new group; never touch the
    # benchmark parent's group or any PID taken from nvidia-smi output.
    if pgid <= 1 or pgid == os.getpgrp():
        raise RuntimeError('refusing to signal a non-isolated process group')
    remaining = wait_group(pgid, 2)
    if remaining:
        print(f'[swifthead worker cleanup] pgid={pgid} residual={remaining}; SIGTERM', flush=True)
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        remaining = wait_group(pgid, 3)
    if remaining:
        print(f'[swifthead worker cleanup] pgid={pgid} residual={remaining}; SIGKILL', flush=True)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        remaining = wait_group(pgid, 3)
    if remaining:
        raise RuntimeError(f'benchmark process group still alive: {remaining}; refusing next method')


def run_eval_worker(config):
    config = Path(config)
    records = [gpu_snapshot('before_worker')]
    a=json.loads(config.read_text())
    env=None
    method=a.get('method')
    if ((method in ('swifthead','swifthead-both') and a.get('target_coarse_backend') in ('unified','compact')) or
        (method in ('swifthead-draft','swifthead-both') and a.get('draft_coarse_backend') in ('unified','compact'))):
        from ..live_epilogue import worker_env
        env=worker_env()
    proc = subprocess.Popen([sys.executable, '-u', '-m', 'swifthead.benchmarks.eval_worker', str(config)],
                            start_new_session=True,env=env)
    try:
        rc = proc.wait()
    finally:
        try:
            cleanup_group(proc.pid)
        finally:
            proc.wait()
            records.append(gpu_snapshot('after_worker_cleanup'))
            (config.parent / 'worker_memory.json').write_text(json.dumps(dict(worker_pid=proc.pid, snapshots=records), indent=2))
    return rc
