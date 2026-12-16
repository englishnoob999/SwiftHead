import os
import subprocess
import sys
from unittest.mock import patch

import pytest
from swifthead.benchmarks import worker_lifecycle as w


def test_refuse_own_group():
    with pytest.raises(RuntimeError, match='non-isolated'):
        w.cleanup_group(os.getpgrp())


def test_residual_child_is_terminated():
    # Simulate a method whose main process exits, leaving a child behind.
    p = subprocess.Popen([sys.executable, '-c',
        'import subprocess,sys; subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"])'],
        start_new_session=True)
    assert p.wait(timeout=10)==0
    try:
        assert w.live_group_members(p.pid)
        w.cleanup_group(p.pid)
        assert not w.live_group_members(p.pid)
    finally:
        if w.live_group_members(p.pid):
            os.killpg(p.pid,9)


def test_snapshot_without_nvidia_smi():
    with patch.object(w.subprocess,'run',side_effect=FileNotFoundError('nvidia-smi')):
        r=w.gpu_snapshot('test')
    assert 'error' in r['gpus'] and 'error' in r['compute_apps']
