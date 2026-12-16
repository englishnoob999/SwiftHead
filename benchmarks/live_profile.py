"""Opt-in CUDA stream diagnostic; nested spans are not additive.

Graph mode times actual replay. Head-stage mode runs the same selected target
configuration eagerly at its physical graph capacity (including zero padding).
No event insertion into captured graphs; no per-step synchronization.
"""
import functools
import time
from collections import defaultdict
import statistics

_active = None


def span_call(name, fn, *args, **kwargs):
    p = _active
    if p is None or not p.active:
        return fn(*args, **kwargs)
    return p.call(name, fn, *args, **kwargs)


def stage_eager():
    return _active is not None and _active.active and _active.head_stages


class LiveProfile:
    def __init__(self, runner):
        import torch
        self.torch = torch
        self.device = runner.device
        self.pending = []
        self.samples = defaultdict(list)
        self.hooks = []
        self.phase = 'unknown'
        self.active = False
        self.head_stages = False
        self.wrap(runner, 'execute_model', 'execute_model', execute=True)
        self.wrap(runner, 'sample', 'sample')
        self.wrap(runner.model, 'compute_logits', 'compute_logits', optional=True)
        self.wrap(runner.sampler, 'sample', 'native_sampler', optional=True)
        self.wrap(runner.sampler, 'apply_sampling_params', 'native_sampling_params', optional=True)
        drafter=getattr(runner,'speculator',None)
        if drafter is not None:
            self.wrap(drafter,'propose','draft_propose',optional=True)
            # Eager sub-stages only; FULL replay bypasses their Python methods.
            for attr in ('_prepare_decode_inputs', '_prefill', '_decode', '_run_model',
                         'sample_draft', 'compute_draft_logits', '_run_multi_step_decode'):
                self.wrap(drafter, attr, 'draft'+attr if attr.startswith('_') else 'draft_'+attr, optional=True)
            self.wrap(drafter.model, 'combine_hidden_states', 'draft_combine_hidden', optional=True)
            seen_managers = set()
            for attr, label in (('prefill_cudagraph_manager','draft_prefill'),
                                ('decode_cudagraph_manager','draft_decode'),
                                ('cudagraph_manager','draft_decode')):
                manager = getattr(drafter,attr,None)
                if manager is not None and id(manager) not in seen_managers:
                    seen_managers.add(id(manager))
                    for method in ('run_fullgraph','run_pw_graph'):
                        self.wrap(manager,method,label+'_'+method,optional=True)
        verifier=getattr(runner,'rejection_sampler',None)
        if verifier is not None:
            # RejectionSampler is a plain callable, not nn.Module.forward.
            self.wrap(verifier,'_verify_in_chunks','native_verify_chunks',optional=True)
            self.wrap(verifier,'_verify','native_verify_kernel_path',optional=True)

    def start(self, *, head_stages=False):
        global _active
        if self.active:raise RuntimeError('profile already active')
        self.pending.clear();self.samples.clear();self.phase='unknown'
        self.head_stages=bool(head_stages);self.active=True;_active=self
        return self.hooks

    def stop(self):
        global _active
        result=self.drain();self.active=False
        if _active is self:_active=None
        return result

    def call(self, name, fn, *args, **kwargs):
        if not self.active or self.torch.cuda.is_current_stream_capturing():
            return fn(*args, **kwargs)
        phase=self.phase
        stream=self.torch.cuda.current_stream(self.device)
        start=self.torch.cuda.Event(enable_timing=True);end=self.torch.cuda.Event(enable_timing=True)
        start.record(stream);t0=time.perf_counter()
        result=fn(*args, **kwargs)
        host_us=(time.perf_counter()-t0)*1e6;end.record(stream)
        self.pending.append((name,phase,start,end,host_us))
        return result

    def wrap(self,obj,attr,name,*,execute=False,optional=False):
        original=getattr(obj,attr,None)
        if not callable(original):
            if optional:return
            raise RuntimeError(f'cannot profile {name}: missing {attr}')
        @functools.wraps(original)
        def wrapped(*args,**kwargs):
            if not self.active:return original(*args,**kwargs)
            if execute:
                s=args[0] if args else kwargs.get('scheduler_output')
                new=getattr(s,'scheduled_new_reqs',None)
                counts=getattr(s,'num_scheduled_tokens',None)
                drafts=getattr(s,'scheduled_spec_decode_tokens',None) or {}
                decode=(new is not None and not new and counts and
                        all(v==1+len(drafts.get(r,())) for r,v in counts.items()))
                self.phase=('spec_decode' if any(drafts.values()) else 'decode') if decode else 'other'
            return self.call(name,original,*args,**kwargs)
        setattr(obj,attr,wrapped);self.hooks.append(name)

    def drain(self,reset=False):
        self.torch.cuda.synchronize(self.device)
        if reset:self.pending.clear();self.samples.clear()
        else:
            for name,phase,a,b,host in self.pending:
                self.samples[(name,phase)].append((a.elapsed_time(b)*1000,host))
            self.pending.clear()
        result={}
        for (name,phase),pairs in sorted(self.samples.items()):
            gpu,host=zip(*pairs)
            def stat(xs):
                ss=sorted(xs)
                return dict(mean_us=statistics.mean(ss),p50_us=statistics.median(ss),
                            p95_us=ss[min(len(ss)-1,int(.95*(len(ss)-1)))],total_us=sum(ss))
            result.setdefault(name,{})[phase]=dict(calls=len(pairs),gpu=stat(gpu),host=stat(host))
        return dict(hooks=self.hooks,timings=result,head_stage_eager=self.head_stages,
                    note='CUDA stream span including launch gaps; nested spans are not additive. Head-stage eager timings are not graph replay timings. Diagnostic only.')
