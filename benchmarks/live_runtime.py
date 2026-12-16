"""Shape-local, optional graph replay and tuning for the existing mixed-bit head.

No graph contains TP collectives, vLLM sampler or external RNG. Graph outputs are
borrowed until the next call on the same worker stream (tokens are cloned).
Only warmup may build graphs; unseen shapes after warmup use eager SwiftHead.
"""
import statistics
import torch
from .graph_plan import bucket_for
from .live_profile import span_call, stage_eager


def coarse_configs(head, m):
    if m <= 2:
        route = 'pop_shared' if head.k // 32 * 40 <= 48 * 1024 else 'pop_global'
        yield dict(route=route, warps=4, rp=1, tile=32)
        for w in (4, 8):
            for rp in (1, 2, 4):
                for r in ('pop_shared', 'pop_global', 'pop_reuse_shared', 'pop_reuse_global'):
                    if r.endswith('shared') and head.k // 32 * 40 > 48 * 1024:
                        continue
                    if r.startswith('pop_reuse_') and rp == 1:
                        continue
                    if (r, w, rp) != (route, 4, 1):
                        yield dict(route=r, warps=w, rp=rp, tile=32)
    else:
        tile = 64 if m < 16 else 128
        yield dict(route='mma_fp16', warps=4, rp=1, tile=tile)
        for w in (4, 8):
            for rp in (1, 2, 4):
                for nw in (1, 2, 4):
                    t = w * 8 * nw
                    if (w, rp, t) != (4, 1, tile):
                        yield dict(route='mma_fp16', warps=w, rp=rp, tile=t)


def same_candidates(a, b):
    # Selection order is not part of the candidate ABI; ID/value pairs are.
    av, ai = a; bv, bi = b
    ap = ai.argsort(dim=1); bp = bi.argsort(dim=1)
    return (torch.equal(ai.gather(1, ap), bi.gather(1, bp)) and
            torch.equal(av.gather(1, ap).view(torch.int16), bv.gather(1, bp).view(torch.int16)))


def greedy_token(values, ids):
    # Same compact sampler's greedy reduction, without allocating a dummy RNG.
    if not values.is_cuda or values.shape[1] > 4096:
        from ..sampler import sample_candidates
        return sample_candidates(values, ids, top_k=1, top_p=1., temperature=0.,
                                 uniform=torch.zeros(len(values), device=values.device))
    import triton
    from ..kernels.sampler import compact_sample
    m, c = values.shape
    out = torch.empty(m, device=values.device, dtype=torch.int64)
    # U is unused in the constexpr greedy branch.
    compact_sample[(m,)](values, ids, values, out, c, 1, 1., 0.,
                         triton.next_power_of_2(c), num_warps=4 if c <= 1024 else 8,
                         enable_fp_fusion=False)
    return out


def timed(fn, device, repeats=12, trials=3):
    # Startup-only synchronization, never in the decode hot path.
    stream = torch.cuda.current_stream(device)
    fn(); fn()
    samples = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        for _ in range(repeats): fn()
        end.record(stream); end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return statistics.median(samples)


class LiveRuntime:
    def __init__(self, head, budget, selector, refiner, *, graph=False, autotune=False,
                 greedy=False, report=None, counters=None, role='target', buckets=None, hybrid=None):
        self.head, self.budget = head, budget
        self.selector, self.refiner = selector, 'warp4' if refiner=='auto' else refiner
        self.graph, self.autotune, self.greedy = graph, autotune, greedy
        self.report = report if report is not None else {}
        self.counters, self.role = counters, role
        self.paths = {}; self.frozen = False; self.active = False
        self.buckets = tuple(buckets or ())
        self.hybrid = hybrid

    def arm(self):
        self.active = True

    def freeze(self):
        self.frozen = True

    def project(self, x, config):
        if self.hybrid is not None:
            return self.hybrid.project(x, config)
        return self.head.candidates(x, self.budget, selector=self.selector, **config)

    def output(self, x, config):
        out = self.project(x, config)
        return greedy_token(*out) if self.greedy else out

    def baseline(self):
        return dict(route='auto', warps=4, rp=1, tile=32, refiner=self.refiner)

    def build(self, x):
        base = self.baseline(); chosen = base
        light = bool(self.buckets) and not self.autotune
        baseline_us = None if light else timed(lambda: self.output(x, base), x.device)
        best_us = baseline_us; accepted = rejected = 0
        if self.autotune:
            # Only same arithmetic family (POP for M<=2, packed MMA otherwise).
            # A second input guards against accidental agreement on one row.
            reference = self.project(x, base)
            x2 = (-x).contiguous(); reference2 = self.project(x2, base)
            for c in coarse_configs(self.head, len(x)):
                for r in ('warp4', 'warp8'):
                    config = dict(c, refiner=r)
                    a = self.project(x, config); b = self.project(x2, config)
                    if not same_candidates(reference, a) or not same_candidates(reference2, b):
                        rejected += 1; continue
                    accepted += 1
                    us = timed(lambda: self.output(x, config), x.device, repeats=8, trials=2)
                    # Avoid switching for negligible timer noise.
                    if us < best_us * .98: chosen, best_us = config, us
        if self.hybrid is not None:
            chosen = self.hybrid.choose(x, chosen, greedy=self.greedy)
            if not light:
                best_us = timed(lambda: self.output(x, chosen), x.device)
        record = dict(config=chosen, selector=chosen.get('selector',self.selector), eager_base_us=baseline_us, eager_selected_us=best_us,
                      tune_accepted=accepted, tune_rejected=rejected, graph=False,
                      dense_torch_us=None if light else timed(lambda: torch.nn.functional.linear(x, self.head.fp16), x.device))
        if not light and chosen.get('backend')!='native':
            # Stage breakdown: independent timings, not an additive E2E model.
            from ..selection import candidate_ids, compact_rescore
            coarse_kw = {k: v for k, v in chosen.items() if k != 'refiner'}
            coarse = (lambda: self.hybrid.coarse(x, chosen)) if self.hybrid is not None else (lambda: self.head.coarse(x, **coarse_kw))
            q = coarse()
            select=lambda: self.hybrid.select(q,chosen) if self.hybrid else candidate_ids(q,self.budget,self.head.n,chosen.get('selector',self.selector))
            ids=select()
            record.update(coarse_us=timed(coarse, x.device),
                          select_us=timed(select, x.device),
                          refine_us=timed(lambda: compact_rescore(x, self.head.fp16, ids, chosen['refiner']), x.device))
        path = dict(config=chosen)
        if self.graph:
            if self.hybrid is not None and self.hybrid.unified is not None:
                # Temporary graphs from Autotune must not compete with the
                # permanent per-capacity graph pools for free VRAM.
                from .startup_memory import trim_tuning_cache
                trim_tuning_cache(x.device,f'{self.role}_before_graph_m{len(x)}')
            static = torch.empty_like(x); static.copy_(x)
            side = torch.cuda.Stream(device=x.device)
            side.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(side):
                self.output(static, chosen); self.output(static, chosen)
            torch.cuda.current_stream(x.device).wait_stream(side)
            torch.cuda.synchronize(x.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                result = self.output(static, chosen)
            path.update(graph=graph, static=static, result=result)
            def replay(z):
                static.copy_(z); graph.replay()
                return result.clone() if self.greedy else result
            # Qualification is against eager SwiftHead, not native FP16 accuracy.
            for z in (x, (-x).contiguous()):
                ref = self.output(z, chosen); got = replay(z)
                ok = torch.equal(ref, got) if self.greedy else same_candidates(ref, got)
                if not ok:
                    raise RuntimeError('SwiftHead CUDA graph replay mismatch against eager path')
            record.update(graph=True, graph_us=None if light else timed(lambda: replay(x), x.device))
        self.report[str(len(x))] = record
        print(f'[swifthead {self.role} runtime] M={len(x)} {record}', flush=True)
        return path

    @torch.inference_mode()
    def prepare_buckets(self):
        if not self.buckets:
            return 0
        # Independent local head graphs; never capture inside a vLLM graph.
        self.arm()
        gen = torch.Generator(device=self.head.fp16.device).manual_seed(42)
        for capacity in self.buckets:
            if capacity not in self.paths:
                x = torch.randn((capacity, self.head.k), generator=gen,
                                device=self.head.fp16.device, dtype=self.head.fp16.dtype)
                self.paths[capacity] = self.build(x)
                if self.hybrid is not None and self.hybrid.unified is not None:
                    del x
                    from .startup_memory import trim_tuning_cache
                    trim_tuning_cache(self.head.fp16.device,f'{self.role}_prepared_m{capacity}')
        self.freeze()
        return len(self.paths)

    def get_path(self, m):
        capacity = bucket_for(m, self.buckets) if self.graph and self.buckets else m
        return capacity, self.paths.get(capacity)

    def stage_tail(self, path, m):
        # Padded rows never leave the head. Zero them to avoid stale/NaN input.
        if m < len(path['static']):
            path['static'][m:].zero_()

    def replay(self, path, m):
        path['graph'].replay()
        if self.counters is not None: self.counters[self.role+'_graph_rows'] += m
        self.count_backend(path.get('config', {}), m)
        if self.counters is not None:
            self.counters[self.role+'_graph_capacity_rows'] += len(path['static'])
        result = path['result']
        return result[:m].clone() if self.greedy else tuple(z[:m] for z in result)

    def count_backend(self, config, m):
        if self.hybrid is not None and self.counters is not None:
            self.counters[self.role+'_'+config.get('backend','packed')+'_rows'] += m
            from .route_detail import detail_enabled,route_key
            if detail_enabled():self.counters[route_key(self.role,config)]+=m

    def from_hidden(self, hidden, indices):
        # LightHead-style staging: gather straight into the captured input,
        # avoiding index_select -> allocated tensor -> static.copy_.
        m = indices.numel(); _, path = self.get_path(m)
        if self.role=='target' and stage_eager():
            # Use selected route at its original graph capacity, but measure
            # individual launches instead of replay. No recapture or retuning.
            config=path['config'] if path else self.baseline()
            if path is not None and 'graph' in path:
                xx=path['static']
                span_call('target_head_stage_input',torch.index_select,hidden,0,indices,out=xx[:m])
                self.stage_tail(path,m)
            else:
                xx=span_call('target_head_stage_input',torch.index_select,hidden,0,indices).contiguous()
            from ..selection import candidate_ids,compact_rescore
            coarse_kw={k:v for k,v in config.items() if k not in ('refiner','backend','selector')}
            q=span_call('target_coarse',self.hybrid.coarse,xx,config) if self.hybrid else span_call('target_coarse',self.head.coarse,xx,**coarse_kw)
            if config.get('backend')=='native':
                vals,ids=span_call('target_selector',lambda:q.max(dim=-1,keepdim=True));ids=ids.to(torch.int32)
            else:
                ids=span_call('target_selector',self.hybrid.select,q,config) if self.hybrid else span_call('target_selector',candidate_ids,q,self.budget,self.head.n,config.get('selector',self.selector))
                vals=span_call('target_refinement',compact_rescore,xx,self.head.fp16,ids,config['refiner'])
            if self.counters is not None:
                self.counters['target_profile_eager_rows']+=m
                self.counters['target_profile_capacity_rows']+=len(xx)
            self.count_backend(config,m)
            return greedy_token(vals[:m],ids[:m]) if self.greedy else (vals[:m],ids[:m])
        if path is not None and 'graph' in path:
            span_call('target_head_stage_input',torch.index_select,hidden,0,indices,out=path['static'][:m])
            self.stage_tail(path, m)
            return span_call('target_head_graph_replay',self.replay,path,m)
        return self(hidden.index_select(0, indices).contiguous())

    def __call__(self, x):
        if not x.is_cuda or not self.active:
            return self.output(x, self.baseline())
        m = len(x); _, path = self.get_path(m)
        if path is None and not self.frozen and not self.buckets:
            path = self.paths[m] = self.build(x)
        if path is not None and 'graph' in path:
            path['static'][:m].copy_(x)
            self.stage_tail(path, m)
            return self.replay(path, m)
        if self.counters is not None: self.counters[self.role+'_runtime_eager_rows'] += m
        config = path['config'] if path else self.baseline()
        self.count_backend(config, m)
        return self.output(x, config)
