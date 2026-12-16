"""Greedy proposal for vLLM standalone AR and EAGLE3 draft heads."""
import functools
import inspect

import torch

from ..head import SwiftHead
DEFAULT_DRAFT_BITS = 2.0
from .live_candidates import greedy_candidate, gather_greedy_candidates, vocab_partition

DRAFT_METHODS = ('swifthead-draft', 'swifthead-both')
TARGET_METHODS = ('swifthead', 'swifthead-both')
DEFAULT_DRAFT_CANDIDATES = 256


def draft_argmax(head, hidden, budget, selector, refiner, start, group, runtime=None):
    if runtime is not None and runtime.greedy:
        return runtime(hidden)
    values, ids = runtime(hidden) if runtime is not None else head.candidates(hidden, budget, selector=selector, refiner=refiner)
    return draft_global_winner(values, ids, start, group)


def draft_global_winner(values, ids, start, group):
    scores, global_ids = gather_greedy_candidates(values, ids, start, group)
    _, winner = greedy_candidate(scores, global_ids)
    return winner.squeeze(1).long()


class DraftGraphCounter:
    """Device counter updated *inside* a captured graph, not by capture-time Python.

    Counts physical sampling rows (including CUDA graph padding), not accepted
    or emitted tokens. Snapshot/reset only after generation has completed.
    """
    def __init__(self, device):
        self.rows = torch.zeros((), dtype=torch.int64, device=device)
        self.padding_rows = torch.zeros_like(self.rows)
        self.padding_invalid = torch.zeros_like(self.rows)
        self.active_invalid = torch.zeros_like(self.rows)
        self.humming_rows = torch.zeros_like(self.rows)
        self.packed_rows = torch.zeros_like(self.rows)
        self.compact_rows = torch.zeros_like(self.rows)
        self.native_rows = torch.zeros_like(self.rows)
        self.detail = {}

    def prepare_details(self, configs):
        from .route_detail import detail_enabled, route_key
        if not detail_enabled():return
        for cfg in configs:
            key=route_key('draft',cfg)
            if key not in self.detail:self.detail[key]=torch.zeros_like(self.rows)

    def guard_tokens(self, token, idx_mapping, vocab):
        """vLLM marks graph padding/dummy requests by idx_mapping == -1.

        A padding hidden state need not be finite. Its token is never a real
        proposal, but standalone AR can still embed it on the next step.
        Never repair or clamp an active request's ID.
        """
        if (idx_mapping.ndim != 1 or idx_mapping.shape != token.shape
                or idx_mapping.device != token.device):
            raise RuntimeError('unexpected draft idx_mapping geometry')
        padding = idx_mapping == -1
        invalid = (token < 0) | (token >= vocab)
        self.padding_rows.add_(padding.sum())
        self.padding_invalid.add_((padding & invalid).sum())
        bad_active = (~padding) & invalid
        self.active_invalid.add_(bad_active.sum())
        # Asynchronous device assertion: no host scalar read inside capture.
        # Active errors must not be concealed by the padding repair.
        torch._assert_async(~bad_active.any(), 'SwiftHead: invalid active draft proposal ID')
        return token.masked_fill(padding, 0)

    def record(self, rows):
        self.rows.add_(rows)

    def record_backend(self, rows, config):
        name=config.get('backend','packed')
        getattr(self,name+'_rows').add_(rows)
        if self.detail:
            from .route_detail import route_key
            key=route_key('draft',config)
            # All routes preallocated before capture, including baseline.
            if key not in self.detail:raise RuntimeError('unprepared draft route detail')
            self.detail[key].add_(rows)

    @torch.inference_mode()
    def snapshot(self, reset=False):
        # RPC may execute outside the inference-mode scope that allocated this
        # tensor, or on a different stream from the replay. Synchronize only here.
        if self.rows.is_cuda: torch.cuda.synchronize(self.rows.device)
        n = int(self.rows.item())
        result = dict(draft_head_seen_rows=n, draft_head_fast_rows=n, draft_graph_rows=n) if n else {}
        for name, counter in (('draft_padding_rows', self.padding_rows),
                              ('draft_padding_invalid_ids', self.padding_invalid),
                              ('draft_active_invalid_ids', self.active_invalid),
                              ('draft_humming_rows', self.humming_rows),
                              ('draft_packed_rows', self.packed_rows),
                              ('draft_compact_rows', self.compact_rows),
                              ('draft_native_rows', self.native_rows)):
            value = int(counter.item())
            if value: result[name] = value
            if reset: counter.zero_()
        for key,counter in self.detail.items():
            value=int(counter.item())
            if value:result[key]=value
            if reset:counter.zero_()
        if reset:
            self.rows.zero_()
            if self.rows.is_cuda: torch.cuda.synchronize(self.rows.device)
        return result


def graph_draft_argmax(head, hidden, budget, selector, refiner):
    # Pure device path. No synchronization, tuning, nested graph capture or
    # Python counters. Same projection for eager calls and captured calls.
    from .live_runtime import greedy_token
    return greedy_token(*head.candidates(hidden, budget, selector=selector, refiner=refiner))


def eagle_target_ids(offsets, draft_vocab, target_vocab, device):
    """Build and validate vLLM's d2t offset mapping once at model load."""
    if not 0 < draft_vocab <= target_vocab:
        raise ValueError('invalid EAGLE3 vocabulary sizes')
    base = torch.arange(draft_vocab, device=device, dtype=torch.long)
    if offsets is None:
        if draft_vocab != target_vocab:
            raise ValueError('missing EAGLE3 draft-to-target mapping')
        return base
    if offsets.shape != (draft_vocab,) or offsets.dtype != torch.int64 or offsets.device != base.device:
        raise ValueError('invalid EAGLE3 d2t offset layout')
    ids = base + offsets
    if not bool(((ids >= 0) & (ids < target_vocab)).all()) or ids.unique().numel() != draft_vocab:
        raise ValueError('EAGLE3 d2t must be injective and in target vocabulary')
    return ids.contiguous()


def map_draft_tokens(token, targets):
    """Never use an invalid local winner as a GPU gather index.

    Invalid local winners remain -1 until the padding guard or active-row check.
    """
    valid = (token >= 0) & (token < targets.numel())
    mapped = targets.index_select(0, token.clamp(0, targets.numel()-1).long())
    return mapped.masked_fill(~valid, -1)


def bind_draft_sampler(drafter, head, budget, selector, refiner, start, group, counts, runtime=None, graph_counter=None, hybrid=None, targets=None, target_vocab=None, draft_vocab=None):
    stock = drafter.sample_draft
    expected = ('hidden_states', 'sample_src_positions', 'idx_mapping',
                'temperature', 'seeds', 'draft_step', 'draft_logits',
                'spec_step_idx', 'num_steps')
    if tuple(inspect.signature(stock).parameters) != expected:
        raise RuntimeError('unexpected vLLM autoregressive draft sample_draft signature')

    @functools.wraps(stock)
    def sample_draft(hidden_states, sample_src_positions, idx_mapping,
                     temperature, seeds, draft_step, draft_logits,
                     spec_step_idx=0, num_steps=1):
        rows = len(hidden_states)
        capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
        invalid = (draft_logits is not None or hidden_states.ndim != 2 or not rows
            or hidden_states.shape[1] != head.k or hidden_states.dtype != head.fp16.dtype
            or hidden_states.device != head.fp16.device)
        if graph_counter is not None:
            # Fail closed: a stock sample baked into a graph cannot be counted
            # as accelerated on replay. All TP ranks must enter the same collective.
            if invalid or (group is None and start != 0) or (group is not None and group.world_size != 2):
                raise RuntimeError('unsupported SwiftHead graph draft sampling contract')
            if group is not None:
                pair=(hybrid.project(hidden_states,hybrid.draft_config(rows)) if hybrid is not None else
                      head.candidates(hidden_states,budget,selector=selector,refiner=refiner))
                token=draft_global_winner(*pair,start,group)
            else:
                token = (hybrid.draft_output(hidden_states) if hybrid is not None else
                         graph_draft_argmax(head, hidden_states, budget, selector, refiner))
            if targets is not None: token = map_draft_tokens(token, targets)
            token = graph_counter.guard_tokens(token, idx_mapping, target_vocab if targets is not None else (draft_vocab if draft_vocab is not None else head.n))
            if capturing:
                graph_counter.record(rows)
                if hybrid is not None: graph_counter.record_backend(rows, hybrid.draft_config(rows))
            else:
                counts['draft_head_seen_rows'] += rows
                counts['draft_head_fast_rows'] += rows
                counts['draft_eager_rows'] += rows
                if hybrid is not None:
                    name='draft_'+hybrid.draft_config(rows).get('backend','packed')+'_rows'
                    counts[name]+=rows
                    from .route_detail import detail_enabled,route_key
                    if detail_enabled():counts[route_key('draft',hybrid.draft_config(rows))]+=rows
            return token
        if not capturing:
            counts['draft_head_seen_rows'] += rows
        if invalid or capturing:
            if not capturing: counts['draft_head_stock_rows'] += rows
            return stock(hidden_states, sample_src_positions, idx_mapping,
                         temperature, seeds, draft_step, draft_logits,
                         spec_step_idx, num_steps)
        token = draft_argmax(head, hidden_states, budget, selector, refiner, start, group, runtime)
        if targets is not None:
            token = map_draft_tokens(token, targets)
            padding = idx_mapping == -1
            torch._assert_async((padding | ((token >= 0) & (token < target_vocab))).all(),
                                'SwiftHead: invalid mapped EAGLE3 proposal ID')
            token = token.masked_fill(padding, 0)
        counts['draft_head_fast_rows'] += rows
        return token

    drafter.sample_draft = sample_draft


def bind_decode_padding(drafter):
    """Initialize inactive input IDs before the first draft decode replay.

    The upstream copy may include stale draft_tokens beyond the real batch.
    Only touch physical padding, never a request-owned input token.
    """
    stock = drafter._prepare_decode_inputs
    if tuple(inspect.signature(stock).parameters) != (
            'input_batch', 'num_rejected', 'num_reqs', 'skip_attn', 'batch_desc'):
        raise RuntimeError('unexpected vLLM draft decode input signature')

    @functools.wraps(stock)
    def prepare(input_batch, num_rejected, num_reqs, skip_attn, batch_desc):
        result = stock(input_batch, num_rejected, num_reqs, skip_attn, batch_desc)
        # Standalone AR decode: one token per real request. The physical
        # token count can exceed it (including PIECEWISE/eager padding).
        end = batch_desc.num_tokens
        if end > num_reqs:
            drafter.input_buffers.input_ids[num_reqs:end].zero_()
        return result

    drafter._prepare_decode_inputs = prepare


def install_draft_head(runner, cfg, counts, runtimes=None, graph_counters=None):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator

    drafter, spec = runner.speculator, runner.speculative_config
    if spec is None or spec.method not in ('draft_model', 'eagle3'):
        raise RuntimeError('SwiftHead draft requires draft_model or eagle3')
    eagle = spec.method == 'eagle3'
    if eagle:
        from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
        from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
        if type(drafter) is not EagleSpeculator or type(drafter.model) is not Eagle3LlamaForCausalLM:
            raise RuntimeError('unsupported EAGLE3 drafter/model class')
        if getattr(drafter, 'use_local_argmax_reduction', False):
            raise RuntimeError('mapped EAGLE3 requires use_local_argmax_reduction=false')
        if get_tp_group().world_size not in (1,2):
            raise RuntimeError('EAGLE3 SwiftHead draft currently requires TP1 or TP2')
    elif type(drafter) is not StandaloneARSpeculator or type(drafter.model) is not Qwen3ForCausalLM:
        raise RuntimeError('unsupported standalone Qwen3 drafter/model class')
    if (spec.draft_sample_method != 'greedy' or drafter.draft_logits is not None
        or spec.rejection_sample_method != 'standard'
        or type(runner.rejection_sampler) is not RejectionSampler
        or drafter.acceptance_estimator is not None or drafter.draft_watermarker is not None
        or spec.enable_adaptive_verification):
        raise RuntimeError('SwiftHead draft requires greedy proposals and standard rejection sampling')
    model_graph = bool(cfg.get('allow_model_graph'))
    if runner.compilation_config.cudagraph_mode != CUDAGraphMode.NONE and not model_graph:
        raise RuntimeError('unexpected vLLM graph mode for eager SwiftHead draft')
    if model_graph and cfg.get('head_graph'):
        raise RuntimeError('nested independent head graphs are not supported')
    if get_pp_group().world_size != 1:
        raise RuntimeError('SwiftHead draft requires pipeline parallel size 1')

    lm = drafter.model.lm_head
    lp = drafter.model.logits_processor
    w = getattr(lm, 'weight', None)
    vocab = int(drafter.model.config.draft_vocab_size) if eagle else drafter.vocab_size
    hidden = int(drafter.model.config.hidden_size) if eagle else drafter.hidden_size
    targets = None; target_vocab = None
    if (not isinstance(lm.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
        or w is None or not w.is_cuda or w.ndim != 2 or w.shape[1] != hidden
        or w.dtype != torch.float16 or not w.is_contiguous() or getattr(lm, 'bias', None) is not None
        or getattr(lp, 'head_dtype', None) not in (None, torch.float16)
        or lp.logits_as_input or lp.soft_cap is not None or lp.scale != 1.0
        or lp.org_vocab_size != vocab or lm.num_embeddings != vocab or lm.org_vocab_size != vocab):
        raise RuntimeError('unsupported SwiftHead draft geometry; require a plain FP16 lm_head')

    rank, group = 0, None
    if lm.tp_size > 1:
        group = get_tp_group()
        if lm.tp_size != group.world_size or vocab > 2**24:
            raise RuntimeError('unsupported SwiftHead draft tensor-parallel layout')
        rank = group.rank_in_group
    if model_graph and group is not None and group.world_size!=2:
        raise RuntimeError('experimental SwiftHead draft graph requires TP1 or TP2')
    start, rows, budget = vocab_partition(
        vocab, w.shape[0], rank, lm.tp_size, cfg.get('draft_candidates', DEFAULT_DRAFT_CANDIDATES))
    shard = lm.shard_indices
    if (shard.org_vocab_start_index, shard.org_vocab_end_index) != (start, start + rows):
        raise RuntimeError('unexpected vLLM draft vocabulary shard')
    before = torch.cuda.memory_allocated(w.device)
    if eagle:
        target_vocab = int(runner.model_config.get_vocab_size())
        if int(drafter.model.config.vocab_size) != target_vocab:
            raise RuntimeError('EAGLE3 target vocabulary mismatch')
        targets = eagle_target_ids(drafter.model.draft_id_to_target_id, vocab, target_vocab, w.device)
    head = SwiftHead(w[:rows], bits=cfg.get('draft_bits', DEFAULT_DRAFT_BITS), iters=cfg.get('fit_iters', 6))
    from ..selection import resolve_selector
    requested_selector=cfg.get('draft_selector') or cfg.get('selector','auto')
    # FlashInfer graph support depends on its exact build. Use the already
    # qualified PyTorch route inside vLLM's draft graphs for this first version.
    selector=resolve_selector(requested_selector,w.device,head_graph=model_graph or cfg.get('head_graph',False))
    if model_graph and selector == 'flash':
        raise RuntimeError('draft model graph requires --draft-selector individual or auto')
    refiner=cfg.get('draft_refiner') or cfg.get('refiner','warp4')
    runtime=None; report={}; graph_counter=None; hybrid=None
    if cfg.get('draft_coarse_backend','packed')!='packed' or refiner=='auto' or selector in ('tune','tune-local'):
        from .hybrid_backend import HybridBackend
        hybrid=HybridBackend(head,budget,selector,refiner,cfg['draft_coarse_backend'],
                             graph=model_graph or bool(cfg.get('head_graph')),native_allowed=group is None,
                             weight_sha=__import__('swifthead.benchmarks.capture',fromlist=['_digest'])._digest(w[:rows]) if cfg['draft_coarse_backend'] in ('unified','compact') else None,
                             role='draft',fit_iters=cfg.get('fit_iters',6))
    if model_graph:
        if graph_counters is None:
            raise RuntimeError('missing draft graph counter registry')
        graph_counter=DraftGraphCounter(w.device)
        graph_counters.append(graph_counter)
        bind_decode_padding(drafter)
        # Compile/load kernels and allocate transient buffers before vLLM captures.
        # Use one fixed route for captured/eager paths; never tune inside capture.
        from .graph_plan import bucket_sizes
        sizes=cfg.get('capture_request_sizes')
        if sizes is None or (not sizes and not cfg.get('serving')):
            sizes=bucket_sizes(int(cfg.get('batch_size',1)))
        if hybrid is not None:
            hybrid.prewarm(sizes)
            from .hybrid_backend import packed_options
            graph_counter.prepare_details([*hybrid.choices.values(),next(packed_options(1,hybrid.refiner))])
        for m in sizes:
            x=torch.zeros((m,head.k),device=w.device,dtype=w.dtype)
            if hybrid is not None: hybrid.draft_output(x)
            else: graph_draft_argmax(head,x,budget,selector,refiner)
        torch.cuda.synchronize(w.device)
        report['graph_mode']=dict(padding_guard='idx_mapping_minus_one',route='auto',warps=4,rp=1,selector=selector,
                                  refiner=refiner,autotune=False,
                                  prewarmed_m=list(sizes),coarse_backend=cfg.get('draft_coarse_backend','packed'))
    elif cfg.get('head_graph') or cfg.get('head_autotune') or hybrid is not None:
        from .live_runtime import LiveRuntime
        runtime=LiveRuntime(head,budget,selector,refiner,
            graph=cfg.get('head_graph',False),autotune=cfg.get('head_autotune',False),
            greedy=group is None,report=report,counters=counts,role='draft',hybrid=hybrid,
            buckets=cfg.get('draft_eager_sizes'))
        if cfg.get('serving'):runtime.prepare_buckets()
        if runtimes is not None:runtimes.append(runtime)
    bind_draft_sampler(drafter, head, budget, selector,
                       refiner, start, group, counts, runtime, graph_counter, hybrid, targets, target_vocab, vocab)
    return dict(draft_speculative_method=spec.method, draft_vocab_size=vocab,
                draft_target_vocab_size=target_vocab if eagle else vocab,
                draft_mapping='d2t_offsets' if eagle else 'identity',
                draft_hybrid=hybrid.info() if hybrid is not None else None,draft_runtime=report,draft_model_graph_requested=model_graph,draft_selector_requested=requested_selector,draft_selector=selector,
                draft_selector_sm=list(torch.cuda.get_device_capability(w.device)),
                draft_tensor_parallel_size=lm.tp_size, draft_vocab_start=start, draft_vocab_end=start+rows, draft_bits=head.weight_bits,
                draft_candidates_per_rank=budget, draft_extra_allocated_bytes=max(
                    0, torch.cuda.memory_allocated(w.device)-before))
