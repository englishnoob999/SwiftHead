"""Environment configuration and vLLM serving entry point."""

import os
from pathlib import Path
import sys


def _choice(env, name, default, choices):
    value = env.get(f'SWIFTHEAD_{name}', default)
    if value not in choices:
        raise ValueError(f'SWIFTHEAD_{name}={value!r}; expected one of {choices}')
    return value


def _positive_int(env, name, default):
    raw = env.get(f'SWIFTHEAD_{name}', str(default))
    if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f'SWIFTHEAD_{name} must be a positive integer')
    return int(raw)


def serve_config(env):
    enabled = env.get('USE_SWIFTHEAD', env.get('SWIFTHEAD_ENABLED', '0'))
    if enabled not in ('0', '1'):
        raise ValueError('USE_SWIFTHEAD must be 0 or 1')
    if enabled == '0':
        return None

    from .benchmarks.hybrid_backend import BACKENDS
    from .quantization import SUPPORTED_BITS
    from .refinement import REFINERS
    from .tile_selection import SELECTORS

    mode = _choice(env, 'MODE', 'target', ('target', 'draft', 'both'))
    method = {'target': 'swifthead', 'draft': 'swifthead-draft', 'both': 'swifthead-both'}[mode]
    widths = tuple(f'{bits:g}' for bits in SUPPORTED_BITS) + ('1.0', '2.0', '3.0')
    return dict(
        method=method, serving=True, temperature=0., top_k=1, top_p=1.,
        bits=float(_choice(env, 'BITS', '1.25', widths)),
        draft_bits=float(_choice(env, 'DRAFT_BITS', '2', widths)),
        candidates=_positive_int(env, 'CANDIDATES', 128),
        draft_candidates=_positive_int(env, 'DRAFT_CANDIDATES', 128),
        fit_iters=_positive_int(env, 'FIT_ITERS', 6),
        target_coarse_backend=_choice(env, 'COARSE_BACKEND', 'unified', BACKENDS),
        draft_coarse_backend=_choice(env, 'DRAFT_COARSE_BACKEND', 'unified', BACKENDS),
        selector=_choice(env, 'SELECTOR', 'tune', SELECTORS),
        draft_selector=_choice(env, 'DRAFT_SELECTOR', 'tune', SELECTORS),
        refiner=_choice(env, 'REFINER', 'auto', (*REFINERS, 'auto')),
        draft_refiner=_choice(env, 'DRAFT_REFINER', 'warp4', (*REFINERS, 'auto')),
        compact_greedy=_choice(env, 'COMPACT_GREEDY', 'on', ('off', 'on', 'audit')),
        target_head_graph=_choice(env, 'TARGET_HEAD_GRAPH', '1', ('0', '1')) == '1',
        serve_max_head_rows=_positive_int(env, 'MAX_HEAD_ROWS', 32),
    )


def _needs_isolated_humming(cfg):
    backends = []
    if cfg['method'] != 'swifthead-draft':
        backends.append(cfg['target_coarse_backend'])
    if cfg['method'] != 'swifthead':
        backends.append(cfg['draft_coarse_backend'])
    return any(backend in ('unified', 'compact') for backend in backends)


def _activate_isolated_humming():
    from importlib.util import find_spec

    root = os.environ.get('SWIFTHEAD_EPILOGUE_ROOT')
    if root:
        spec = find_spec('humming')
        if spec and spec.origin and Path(spec.origin).resolve().parent == Path(root).resolve() / 'humming':
            return

    # An already imported Humming may own live native modules and JIT caches.
    # Never replace that package in a running process.
    if any(name == 'humming' or name.startswith('humming.') for name in sys.modules):
        raise RuntimeError('SwiftHead unified/compact must initialize before Humming is imported; restart vLLM with SwiftHead enabled')

    from .live_epilogue import worker_env
    env = worker_env()
    root = env['SWIFTHEAD_EPILOGUE_ROOT']
    sys.path.insert(0, root)
    for name in ('PYTHONPATH', 'HUMMING_CACHE_DIR', 'HUMMING_DISABLE_PARALLEL_BUILD',
                 'SWIFTHEAD_EPILOGUE_ROOT', 'SWIFTHEAD_EPILOGUE_ID'):
        os.environ[name] = env[name]


def register():
    # The same plugin name and JSON contract are used by existing benchmarks.
    if os.environ.get('SWIFTHEAD_LIVE_CONFIG'):
        from .benchmarks.live import register as install
        install()
        return

    cfg = serve_config(os.environ)
    if cfg is None:
        return
    if _needs_isolated_humming(cfg):
        _activate_isolated_humming()

    from .benchmarks.live import register as install
    install(cfg)


def serve_worker_config(settings, runner):
    """Bind server-independent settings to the worker before any head setup."""
    from .benchmarks.graph_plan import bucket_sizes
    from vllm.config.compilation import CUDAGraphMode

    parallel = runner.parallel_config
    if (parallel.tensor_parallel_size not in (1, 2) or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1 or getattr(parallel, 'nnodes', 1) != 1
        or parallel.distributed_executor_backend not in (None, 'uni', 'mp')
        or getattr(parallel, 'prefill_context_parallel_size', 1) != 1
        or getattr(parallel, 'decode_context_parallel_size', 1) != 1
        or getattr(parallel, 'enable_dbo', False)):
        raise RuntimeError('SwiftHead serving requires local TP1/TP2 with PP, DP, context parallelism and DBO disabled')
    if getattr(runner, 'lora_config', None) is not None or getattr(runner, 'batch_sharder', None) is not None:
        raise RuntimeError('SwiftHead serving requires LoRA and batch-sharded sampling to be disabled')

    spec = runner.speculative_config
    if spec is not None and (spec.method != 'eagle3' or spec.draft_sample_method != 'greedy'
                             or spec.rejection_sample_method != 'standard' or spec.enable_adaptive_verification):
        raise RuntimeError('SwiftHead serving supports EAGLE3 with greedy proposals and standard verification')
    if spec is None and settings['method'] != 'swifthead':
        raise RuntimeError('SWIFTHEAD_MODE=draft/both requires an EAGLE3 --speculative-config')

    compilation = runner.compilation_config
    model_graph = compilation.cudagraph_mode != CUDAGraphMode.NONE
    requests = runner.scheduler_config.max_num_seqs
    max_rows = min(settings['serve_max_head_rows'], requests * (1 + (spec.num_speculative_tokens if spec else 0)))
    return dict(settings, allow_model_graph=model_graph,
                capture_request_sizes=getattr(compilation, 'decode_cudagraph_capture_request_sizes', None) if model_graph else None,
                batch_size=requests, target_graph_sizes=bucket_sizes(max_rows),
                draft_eager_sizes=bucket_sizes(min(requests, settings['serve_max_head_rows'])))
