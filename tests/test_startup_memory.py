from unittest.mock import patch, MagicMock
import pytest
from swifthead.benchmarks.startup_memory import release_startup_cache


def test_release_reports_and_releases_only_cache():
    with patch('torch.cuda.device',return_value=MagicMock()), \
         patch('torch.cuda.is_current_stream_capturing',return_value=False), \
         patch('torch.cuda.synchronize') as sync, \
         patch('torch.cuda.mem_get_info',side_effect=[(100,1000),(400,1000)]), \
         patch('torch.cuda.memory_allocated',return_value=200), \
         patch('torch.cuda.memory_reserved',side_effect=[500,200]), \
         patch('swifthead.benchmarks.startup_memory.gc.collect') as gc, \
         patch('torch.cuda.empty_cache') as empty, \
         patch('swifthead.benchmarks.worker_lifecycle.gpu_snapshot',return_value={}):
        r=release_startup_cache('cuda:0','test')
        assert r['before']['reserved']==500 and r['after']['reserved']==200
        assert r['before']['allocated']==r['after']['allocated']==200
        assert r['after']['free']==400
        sync.assert_called_once();gc.assert_called_once();empty.assert_called_once()


def test_no_release_during_capture():
    with patch('torch.cuda.device',return_value=MagicMock()), \
         patch('torch.cuda.is_current_stream_capturing',return_value=True), \
         patch('torch.cuda.empty_cache') as empty:
        with pytest.raises(RuntimeError,match='capture'):
            release_startup_cache('cuda:0','test')
        empty.assert_not_called()
