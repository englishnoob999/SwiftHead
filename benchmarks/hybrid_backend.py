"""Opt-in shape-local choice of packed SwiftHead or Humming wide E4M3.
Only coarse projection changes. Candidate selection and original FP16 refinement
are shared. Decisions are prepared outside capture and never benchmarked at replay.
"""
import os
import torch

# Speed-first SwiftHead shortlist; all other ablations remain explicitly selectable.
AUTO_REFINERS = ('warp4', 'warp8', 'tiled', 'sorted4', 'sorted8', 'tc16k128', 'tc32')

# Opt-in until real GPU measurements validate the experimental kernels.
# The full set remains accessible through --refiner even without autotune.
def refiner_options(k, aligned=True):
    mode=os.getenv('SWIFTHEAD_VECTOR_REFINE','0')
    if mode not in ('0','1','full'):raise ValueError('SWIFTHEAD_VECTOR_REFINE must be 0, 1 or full')
    if mode=='0' or k%8 or not aligned:return AUTO_REFINERS
    if mode=='full':
        from ..refinement import VECTOR
        return AUTO_REFINERS+tuple(VECTOR)
    return AUTO_REFINERS+('vraw16','vsort16','vsort32','vreuse16x2','vreuse32x2','vhead16x4','vhead32x4')


BACKENDS = ('packed', 'auto', 'humming', 'unified', 'compact')


def packed_options(m, refiner):
    base = dict(route='auto', warps=4, rp=1, tile=32, refiner=refiner)
    yield base
    if m > 2:
        for rp, tile in ((2,128),(4,128),(8,64)):
            # Avoid gratuitous register/row padding at small M.
            if m > 16*(rp//2):
                yield dict(route='mma_fp16',warps=4,rp=rp,tile=tile,refiner=refiner)


def candidate_quality(pair, ref_ids, ref_winner):
    from .live_runtime import greedy_token
    values, ids = pair
    ids = ids.long()
    # Compare only against the sampled FP16 reference rows.
    ids = ids[:len(ref_ids)]; values = values[:len(ref_ids)]
    s = ids.sort(dim=1).values
    j = torch.searchsorted(s, ref_ids.contiguous())
    hits = (j < s.shape[1]) & (s.gather(1,j.clamp(max=s.shape[1]-1)) == ref_ids)
    return dict(recall=float(hits.float().mean()),
                top1=float((greedy_token(values,ids)==ref_winner).float().mean()))


def quality_ok(base, candidate, recall_drop=.005):
    # Deliberately conservative: no aggregate top-1 regression on the probes.
    # This is an empirical startup screen, NOT a guarantee of live accuracy.
    return (candidate['top1'] >= base['top1'] and
            candidate['recall'] >= base['recall']-recall_drop)


def refiner_metrics(refs, values, ids):
    """Diagnostic quality against warp4 on the same IDs, never a bit-match veto."""
    from .live_runtime import greedy_token
    if any(v.shape!=a.shape or v.dtype!=a.dtype or v.device!=a.device
           or not bool(torch.isfinite(v).all()) for a,v in zip(refs,values)):
        return dict(eligible=False,bit_exact=False,greedy_match=None,
                    top20_recall=None,max_abs=None)
    exact=True;greedy=[];recall=[];errors=[]
    for a,v,i in zip(refs,values,ids):
        exact=exact and torch.equal(a.view(torch.int16),v.view(torch.int16))
        greedy.append(float((greedy_token(a,i)==greedy_token(v,i)).float().mean()))
        k=min(20,a.shape[1]);aa=a.topk(k,dim=1).indices;vv=v.topk(k,dim=1).indices
        recall.append(float((aa[:,:,None]==vv[:,None,:]).any(dim=2).float().mean()))
        errors.append(float((a.float()-v.float()).abs().max()))
    return dict(eligible=True,bit_exact=exact,greedy_match=sum(greedy)/len(greedy),
                top20_recall=sum(recall)/len(recall),max_abs=max(errors))


class HybridBackend:
    def __init__(self, head, budget, selector, refiner, requested='packed', *, graph=False, native_allowed=False, weight_sha=None, role='target', fit_iters=6):
        if requested not in BACKENDS: raise ValueError(requested)
        self.auto_refiner = refiner == 'auto'
        self.auto_selector = selector in ('tune','tune-local')
        self.head, self.budget, self.selector, self.refiner = head,budget,selector,'warp4' if self.auto_refiner else refiner
        self.requested, self.graph = requested,graph
        self.projection = None; self.choices={}; self.report={}; self.unified=None
        self.reason = 'packed requested'
        if requested=='packed': return
        sm=torch.cuda.get_device_capability(head.fp16.device)
        # Only SM89 has been measured for this exact Humming integration.
        # Explicit humming allows other GPUs to be tested, never silently substituted.
        if requested in ('auto','unified') and sm != (8,9):
            self.reason=f'auto: Humming wide E4M3 not yet qualified on SM{sm[0]}{sm[1]}'
            if requested=='unified':
                from .unified_backend import UnifiedRoutes
                self.unified=UnifiedRoutes(self,native_allowed=native_allowed,weight_sha=weight_sha,role=role,fit_iters=fit_iters)
            return
        try:
            import humming
        except ModuleNotFoundError as exc:
            if requested=='auto' and exc.name=='humming':
                self.reason='auto: humming not installed'; return
            raise
        if getattr(head,'rotation',0) or head.g!=1:
            if requested=='auto': self.reason='auto: unsupported head geometry'; return
            raise ValueError('Humming requires unrotated single-group head')
        # Reuse the exact conversion verified by profile_humming, no refit.
        from .profile_humming import Projection
        self.projection=Projection(head,'fp8','wide')
        self.reason='wide/fp8 available'
        gen=torch.Generator(device=head.fp16.device).manual_seed(42)
        x=torch.randn((4,head.k),device=head.fp16.device,dtype=head.fp16.dtype,generator=gen)
        self.preflight=self.projection.verify(head,x)
        if requested in ('unified','compact'):
            from .unified_backend import UnifiedRoutes
            self.unified=UnifiedRoutes(self,native_allowed=native_allowed,weight_sha=weight_sha,role=role,fit_iters=fit_iters)

    def info(self):
        return dict(requested=self.requested,reason=self.reason,
                    humming_bytes=self.projection.bytes if self.projection is not None else 0,
                    preflight_rmse=getattr(self,'preflight',None),shapes=self.report)

    def coarse(self,x,config):
        if config.get('backend')=='native':return torch.nn.functional.linear(x,self.head.fp16)
        if config.get('backend')=='compact':return self.unified.compact.keys(x,config['width'],config['local'])
        if config.get('backend')=='humming':
            return self.projection(x)
        return self.head.coarse(x,**{k:v for k,v in config.items() if k not in ('backend','refiner','selector')})

    def select(self,q,config):
        from ..selection import candidate_ids
        if config.get('backend')=='native':return q.argmax(dim=-1,keepdim=True).to(torch.int32)
        if config.get('backend')=='compact':
            from ..humming_epilogue import merge_keys
            return merge_keys(q,self.head.n,config['width'],config['local'],self.budget)
        return candidate_ids(q,self.budget,self.head.n,self.selected_selector(config))

    def project(self,x,config):
        from ..selection import candidate_ids,compact_rescore
        if config.get('backend')=='native':
            v,i=self.coarse(x,config).max(dim=-1,keepdim=True)
            return v,i.to(torch.int32)
        if config.get('backend') not in ('humming','compact'):
            return self.head.candidates(x,self.budget,selector=self.selected_selector(config),
                                        **{k:v for k,v in config.items() if k not in ('backend','selector')})
        ids=self.select(self.coarse(x,config),config)
        return compact_rescore(x,self.head.fp16,ids,config['refiner']),ids

    def selected_selector(self,config):
        return config.get('selector','individual' if self.auto_selector else self.selector)

    def output(self,x,config,greedy):
        from .live_runtime import greedy_token
        pair=self.project(x,config)
        return greedy_token(*pair) if greedy else pair

    def choose(self,x,base=None,*,greedy=False):
        """Tune once per physical shape, using full candidate path timings."""
        from .live_runtime import timed,same_candidates
        m=len(x)
        if m in self.choices:return self.choices[m]
        base=dict(base or next(packed_options(m,self.refiner)))
        if self.auto_refiner:
            base['refiner']='warp4'
        if self.unified is not None:
            chosen,rec=self.unified.choose(x,base,greedy)
            self.choices[m]=chosen;self.report[str(m)]=rec
            print(f'[swifthead unified] M={m} {rec}',flush=True)
            return chosen
        if self.projection is None:
            if self.auto_selector or self.auto_refiner:
                sr=rr=None
                if self.auto_selector:base,sr=self.tune_selector(x,base,greedy)
                if self.auto_refiner:base,rr=self.tune_refiner(x,base,greedy)
                self.report[str(m)] = dict(selected=base,refinement=rr,selection=sr)
            self.choices[m]=base; return base
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('hybrid tuning inside capture')
        # Forced backend still runs preflight; quality measurement is reported,
        # not a veto, for controlled ablation experiments.
        def measure(c):
            fn=lambda:self.output(x,c,greedy)
            if self.graph:
                from .profile_large_m import graph_us
                return graph_us(fn,x.device,3,2)
            return timed(fn,x.device,repeats=3,trials=2)
        # Synthetic startup probes: x and -x. Reuse identical physical shapes.
        z=(-x).contiguous()
        ref_a=self.project(x,base);ref_b=self.project(z,base)
        probes=[]
        for xx in (x,z):
            native=torch.nn.functional.linear(xx[:min(m,16)],self.head.fp16)
            probes.append((native.topk(min(100,self.budget,self.head.n),dim=1).indices,native.argmax(dim=1)))
        def metrics(a,b):
            qa=candidate_quality(a,*probes[0]);qb=candidate_quality(b,*probes[1])
            return {k:(qa[k]+qb[k])/2 for k in qa}
        baseline_quality=metrics(ref_a,ref_b)
        chosen=base;best=measure(base);entries=[dict(config=base,us=best,quality=baseline_quality,eligible=True)]
        if self.requested=='auto':
            for c in packed_options(m,self.refiner):
                if c==base:continue
                a=self.project(x,c);b=self.project(z,c)
                ok=same_candidates(ref_a,a) and same_candidates(ref_b,b)
                us=measure(c) if ok else None
                entries.append(dict(config=c,us=us,eligible=ok))
                if ok and us<best*.98:chosen,best=c,us
        hc=dict(backend='humming',refiner=self.refiner)
        ha=self.project(x,hc);hb=self.project(z,hc)
        q=metrics(ha,hb);ok=quality_ok(baseline_quality,q)
        # Validate the whole output, not just sampled quality rows.
        for v,i in (ha,hb):
            if not bool(torch.isfinite(v).all() & ((i>=0)&(i<self.head.n)).all()):
                raise RuntimeError('Humming produced invalid candidates')
        us=measure(hc)
        entries.append(dict(config=hc,us=us,quality=q,eligible=ok))
        if self.requested=='humming' or (ok and us<best*.98):chosen,best=hc,us
        refinement=selection=None
        if self.auto_selector:
            chosen,selection=self.tune_selector(x,chosen,greedy)
            best=measure(chosen)
        if self.auto_refiner:
            chosen,refinement=self.tune_refiner(x,chosen,greedy)
            best=measure(chosen)
        self.choices[m]=chosen
        self.report[str(m)]=dict(selected=chosen,selected_us=best,timing='graph' if self.graph else 'eager',
                                 synthetic_probe_rows=2*min(m,16),candidates=entries,refinement=refinement,selection=selection)
        print(f'[swifthead hybrid] M={m} {self.report[str(m)]}',flush=True)
        return chosen

    def tune_selector(self,x,config,greedy=False):
        """Tune the full path at startup; report quality without bit-match veto.
        Approximate local pruning is opt-in (tune-local). Graph FlashInfer is
        explicit because a failed CUDA capture cannot safely be retried here.
        """
        from ..tile_selection import options
        from ..selection import resolve_selector
        from .live_runtime import timed
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('selector tuning inside capture')
        z=(-x).contiguous();base=dict(config,selector='individual')
        probes=[]
        for xx in (x,z):
            native=torch.nn.functional.linear(xx[:min(len(x),16)],self.head.fp16)
            probes.append((native.topk(min(100,self.budget,self.head.n),dim=1).indices,native.argmax(dim=1)))
        def measure(c):
            fn=lambda:self.output(x,c,greedy)
            if self.graph:
                from .profile_large_m import graph_us
                return graph_us(fn,x.device,5,3)
            return timed(fn,x.device,repeats=5,trials=3)
        import os
        flash='flash' if not self.graph and resolve_selector('auto',x.device)=='flash' else False
        graph_flash=os.getenv('SWIFTHEAD_FLASH_GRAPH','0')
        if self.graph and graph_flash in ('1','8192','4096'):
            # Explicit opt-in after standalone graph qualification.
            flash='flashgraph' if graph_flash=='1' else 'flashgraph'+graph_flash
        entries=[];chosen=base;best=None;baseline=None
        for method in options(self.head.n,self.budget,local=self.selector=='tune-local',flash=flash):
            c=dict(base,selector=method);metrics=[]
            for xx,ref in zip((x,z),probes):
                v,i=self.project(xx,c)
                if not bool(torch.isfinite(v).all() & ((i>=0)&(i<self.head.n)).all()):
                    raise RuntimeError(f'invalid selector output: {method}')
                si=i.sort(dim=1).values
                if bool((si[:,1:]==si[:,:-1]).any()):raise RuntimeError(f'duplicate selector IDs: {method}')
                metrics.append(candidate_quality((v,i),*ref))
                del v,i,si
            q={k:sum(v[k] for v in metrics)/len(metrics) for k in metrics[0]}
            us=measure(c);entries.append(dict(method=method,us=us,quality=q))
            if baseline is None:baseline=us
            if best is None or us<best:chosen,best=c,us
        if best>=baseline*.98:chosen,best=base,baseline
        report=dict(selected=chosen['selector'],selected_us=best,candidates=entries,policy='speed_first_finite',probe_rows=2*min(len(x),16))
        print(f'[swifthead selector] M={len(x)} {report}',flush=True)
        return chosen,report

    def tune_refiner(self,x,config,greedy=False):
        """Speed-first on identical candidate IDs. Record numerical differences,
        but do not require equivalence to warp4. Invalid outputs are rejected.
        Same-path graph/eager qualification is independently performed by runtime.
        """
        from ..selection import candidate_ids,compact_rescore
        from .live_runtime import timed
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('refiner tuning inside capture')
        base=dict(config,refiner='warp4');z=(-x).contiguous()
        i=self.select(self.coarse(x,base),base)
        j=self.select(self.coarse(z,base),base)
        a=compact_rescore(x,self.head.fp16,i,'warp4');b=compact_rescore(z,self.head.fp16,j,'warp4')
        def measure(c):
            fn=lambda:self.output(x,c,greedy)
            if self.graph:
                from .profile_large_m import graph_us
                return graph_us(fn,x.device,5,3)
            return timed(fn,x.device,repeats=5,trials=3)
        baseline_us=measure(base);best=baseline_us;chosen=base
        entries=[dict(method='warp4',us=best,eligible=True,bit_exact=True,
                      greedy_match=1.,top20_recall=1.,max_abs=0.)]
        for r in refiner_options(x.shape[1], x.data_ptr()%16==0 and self.head.fp16.data_ptr()%16==0)[1:]:
            # TC diagonal variants were slower at small M; preserve as explicit
            # ablations. Avoid compiling/timing them for every small bucket.
            if r.startswith('tc') and len(x)<128:continue
            av=compact_rescore(x,self.head.fp16,i,r);bv=compact_rescore(z,self.head.fp16,j,r)
            q=refiner_metrics((a,b),(av,bv),(i,j))
            del av,bv
            c=dict(base,refiner=r);us=measure(c) if q['eligible'] else None
            entries.append(dict(method=r,us=us,**q))
            if q['eligible'] and us<best:chosen,best=c,us
        # Do not replace the baseline for a difference within timer noise.
        if best>=baseline_us*.98:chosen,best=base,baseline_us
        report=dict(selected=chosen['refiner'],selected_us=best,candidates=entries,
                    probe_rows=2*len(x),policy='speed_first_finite',switch_margin=.02)
        print(f'[swifthead refiner] M={len(x)} {report}',flush=True)
        return chosen,report

    def prewarm(self,sizes):
        if self.projection is None and self.unified is None and not self.auto_refiner and not self.auto_selector:return
        dev=self.head.fp16.device
        gen=torch.Generator(device=dev).manual_seed(42)
        for m in sizes:
            x=torch.randn((m,self.head.k),device=dev,dtype=self.head.fp16.dtype,generator=gen)
            c=self.choose(x,greedy=True)
            self.output(x,c,True)
            if self.unified is not None:
                del x
                from .startup_memory import trim_tuning_cache
                trim_tuning_cache(dev,f'draft_prepared_m{m}')

    def draft_config(self,m):
        # No unqualified Humming shape may be first invoked inside capture.
        return self.choices.get(m, next(packed_options(m,self.refiner)))

    def draft_output(self,x):
        # Python dispatch is resolved at capture time; no nested graphs or tuning.
        return self.output(x,self.draft_config(len(x)),True)
