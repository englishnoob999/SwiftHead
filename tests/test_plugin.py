import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from swifthead import plugin


def test_opt_in_and_public_settings():
    assert plugin.serve_config({'SWIFTHEAD_BITS': 'invalid'}) is None
    assert plugin.serve_config({'USE_SWIFTHEAD': '0', 'SWIFTHEAD_ENABLED': '1'}) is None
    assert plugin.serve_config({'SWIFTHEAD_ENABLED': '1'})['method'] == 'swifthead'
    cfg = plugin.serve_config({'USE_SWIFTHEAD': '1', 'SWIFTHEAD_MODE': 'both',
                               'SWIFTHEAD_BITS': '2', 'SWIFTHEAD_DRAFT_CANDIDATES': '64'})
    assert (cfg['method'], cfg['bits'], cfg['draft_bits']) == ('swifthead-both', 2., 2.)
    assert (cfg['candidates'], cfg['draft_candidates'], cfg['temperature']) == (128, 64, 0.)
    assert (cfg['target_coarse_backend'], cfg['draft_coarse_backend']) == ('unified', 'unified')
    assert (cfg['selector'], cfg['draft_selector']) == ('tune', 'tune')
    assert (cfg['refiner'], cfg['draft_refiner']) == ('auto', 'warp4')
    assert cfg['compact_greedy'] == 'on'
    assert cfg['target_head_graph'] is True
    overrides = plugin.serve_config({'USE_SWIFTHEAD': '1', 'SWIFTHEAD_TARGET_HEAD_GRAPH': '0',
                                     'SWIFTHEAD_COARSE_BACKEND': 'packed', 'SWIFTHEAD_SELECTOR': 'individual',
                                     'SWIFTHEAD_REFINER': 'warp4'})
    assert overrides['target_head_graph'] is False
    assert (overrides['target_coarse_backend'], overrides['selector'], overrides['refiner']) == ('packed', 'individual', 'warp4')


@pytest.mark.parametrize('setting,value', [('USE_SWIFTHEAD', 'yes'), ('SWIFTHEAD_BITS', '4'),
                                           ('SWIFTHEAD_CANDIDATES', '0'), ('SWIFTHEAD_COARSE_BACKEND', 'unknown')])
def test_invalid_public_settings(setting, value):
    with pytest.raises(ValueError, match=setting):
        plugin.serve_config({'USE_SWIFTHEAD': '1', setting: value})


def test_register_preserves_benchmark_contract_and_serving_opt_in(monkeypatch):
    adapter = ModuleType('swifthead.benchmarks.live')
    adapter.register = Mock()
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    activate = Mock()
    monkeypatch.setattr(plugin, '_activate_isolated_humming', activate)
    with patch.dict(os.environ, {}, clear=True):
        plugin.register()
        adapter.register.assert_not_called()
        os.environ['USE_SWIFTHEAD'] = '1'
        plugin.register()
        cfg = adapter.register.call_args.args[0]
        assert cfg['serving']
        assert (cfg['bits'], cfg['draft_bits']) == (1.25, 2.)
        for role in ('', 'draft_'):
            assert cfg[f'{role}candidates'] == 128
        assert (cfg['target_coarse_backend'], cfg['draft_coarse_backend']) == ('unified', 'unified')
        assert (cfg['selector'], cfg['draft_selector']) == ('tune', 'tune')
        assert (cfg['refiner'], cfg['draft_refiner']) == ('auto', 'warp4')
        assert cfg['target_head_graph'] and cfg['compact_greedy'] == 'on'
        os.environ['SWIFTHEAD_LIVE_CONFIG'] = 'existing-benchmark.json'
        plugin.register()
        adapter.register.assert_called_with()
        activate.assert_called_once_with()


@pytest.mark.parametrize('backend', [None, 'compact'])
def test_activates_isolated_humming_during_registration(monkeypatch, tmp_path, backend):
    isolated = tmp_path / 'isolated'
    (isolated / 'humming').mkdir(parents=True)
    (isolated / 'humming' / '__init__.py').write_text('')
    epilogue = ModuleType('swifthead.live_epilogue')
    epilogue.worker_env = Mock(return_value=dict(
        SWIFTHEAD_EPILOGUE_ROOT=str(isolated), SWIFTHEAD_EPILOGUE_ID='test',
        PYTHONPATH=str(isolated), HUMMING_CACHE_DIR=str(isolated / 'jit-cache'),
        HUMMING_DISABLE_PARALLEL_BUILD='1',
    ))
    monkeypatch.setitem(sys.modules, epilogue.__name__, epilogue)
    adapter = ModuleType('swifthead.benchmarks.live')
    adapter.register = Mock()
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    env = {'USE_SWIFTHEAD': '1'}
    if backend is not None:
        env['SWIFTHEAD_COARSE_BACKEND'] = backend
    with patch.dict(os.environ, env, clear=True):
        plugin.register()
        assert sys.path[0] == str(isolated)
        assert os.environ['PYTHONPATH'] == str(isolated)
        assert adapter.register.call_args.args[0]['target_coarse_backend'] == (backend or 'unified')
        plugin.register()
        epilogue.worker_env.assert_called_once_with()


def test_compact_rejects_humming_imported_before_plugin(monkeypatch):
    monkeypatch.setitem(sys.modules, 'humming', ModuleType('humming'))
    with patch.dict(os.environ, {'USE_SWIFTHEAD': '1', 'SWIFTHEAD_COARSE_BACKEND': 'compact'}, clear=True):
        with pytest.raises(RuntimeError, match='before Humming is imported'):
            plugin.register()


def test_worker_sizes_and_unsupported_mode(monkeypatch):
    compilation = ModuleType('vllm.config.compilation')
    compilation.CUDAGraphMode = SimpleNamespace(NONE=0)
    monkeypatch.setitem(sys.modules, compilation.__name__, compilation)
    worker = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1,
                                        data_parallel_size=1, distributed_executor_backend='mp'),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        compilation_config=SimpleNamespace(cudagraph_mode=1, decode_cudagraph_capture_request_sizes=[1, 8]),
        speculative_config=SimpleNamespace(method='eagle3', draft_sample_method='greedy',
                                           rejection_sample_method='standard', enable_adaptive_verification=False,
                                           num_speculative_tokens=3),
    )
    cfg = plugin.serve_config({'USE_SWIFTHEAD': '1', 'SWIFTHEAD_MODE': 'both',
                               'SWIFTHEAD_MAX_HEAD_ROWS': '16'})
    initialized = plugin.serve_worker_config(cfg, worker)
    assert initialized['target_graph_sizes'] == list(range(1, 17))
    assert initialized['capture_request_sizes'] == [1, 8]
    assert 'target_graph_sizes' not in cfg
    worker.speculative_config = None
    with pytest.raises(RuntimeError, match='requires an EAGLE3'):
        plugin.serve_worker_config(cfg, worker)
