"""Speed-first whole-head selection; independent shape/role caches.
Native here is dense FP16 linear + greedy reduction, not a vLLM sampler bypass.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from ..live_epilogue import CompactProjection, VERSION
from ..humming_epilogue import GEOMETRIES, compact_columns


def geometry_options(role=None):
    raw=os.getenv('SWIFTHEAD_EPILOGUE_GEOMETRIES','32x1,64x1,32x2,64x2,32x4,64x4')
    if role in ('target','draft'):
        raw=os.getenv(f'SWIFTHEAD_{role.upper()}_EPILOGUE_GEOMETRIES',raw)
    if raw.strip().lower()=='none':return []
    try: geoms=list(dict.fromkeys(tuple(map(int,x.lower().split('x'))) for x in raw.split(',')))
    except ValueError as e:raise ValueError('bad SWIFTHEAD_EPILOGUE_GEOMETRIES') from e
    if not geoms or any(g not in GEOMETRIES for g in geoms):raise ValueError('unsupported compact geometry')
    return geoms


def backend_name(config):
    return {'humming':'humming','compact':'compact','native':'native'}.get(config.get('backend'),'packed')


def code_identity():
    root=Path(__file__).resolve().parents[1]
    h=hashlib.sha256()
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix in ('.py','.cu','.cuh','.cpp','.h') and ('tests' not in p.parts):
            h.update(str(p.relative_to(root)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def atomic_write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(data,f,indent=2,sort_keys=True);f.write('\n')
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


class RouteCache:
    def __init__(self,identity):
        self.identity=identity
        root=Path(os.getenv('SWIFTHEAD_ROUTE_CACHE',str(Path.home()/'.cache/swifthead/routes')))
        self.mode=os.getenv('SWIFTHEAD_ROUTE_CACHE_MODE','on')
        if self.mode not in ('on','off','refresh'):raise ValueError('bad route cache mode')
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        self.root=root/key

    def read(self,m):
        if self.mode!='on':return None
        try:r=json.loads((self.root/f'm{m}.json').read_text())
        except (OSError,ValueError):return None
        if not isinstance(r,dict) or r.get('identity')!=self.identity or r.get('m')!=m:return None
        record=r.get('record')
        return record if isinstance(record,dict) and isinstance(record.get('selected'),dict) else None

    def write(self,m,record):
        if self.mode!='off':atomic_write(self.root/f'm{m}.json',dict(identity=self.identity,m=m,record=record))


class UnifiedRoutes:
    def __init__(self,backend,*,native_allowed,weight_sha,role,fit_iters):
        self.b=backend;h=backend.head;self.native_allowed=native_allowed
        self.geoms=geometry_options(role);self.compact=None
        if self.geoms and backend.projection is not None and torch.cuda.get_device_capability(h.fp16.device)==(8,9) and len(h.ks)==1:
            self.compact=CompactProjection(backend.projection,h.n)
        if backend.requested=='compact' and self.compact is None:raise RuntimeError('compact requested but unavailable')
        p=torch.cuda.get_device_properties(h.fp16.device)
        identity=dict(version=VERSION,code=code_identity(),humming=os.getenv('SWIFTHEAD_EPILOGUE_ID',''),
            torch=str(torch.__version__),cuda=str(torch.version.cuda),device=p.name,sm=[p.major,p.minor],
            device_uuid=str(getattr(p,'uuid','')),memory=p.total_memory,role=role,weight_sha=weight_sha,
            n=h.n,k=h.k,bits=h.weight_bits,fit_iters=fit_iters,budget=backend.budget,
            selector=backend.selector,refiner=backend.refiner,auto_refiner=backend.auto_refiner,
            requested=backend.requested,graph=backend.graph,native_allowed=native_allowed,
            geoms=[list(g) for g in self.geoms],flash=os.getenv('SWIFTHEAD_FLASH_GRAPH','0'),
            cublas=os.getenv('CUBLAS_WORKSPACE_CONFIG',''),vector_refine=os.getenv('SWIFTHEAD_VECTOR_REFINE','0'))
        self.identity=identity
        self.cache_enabled=bool(weight_sha)

    def options(self,m,base):
        b=self.b
        if b.requested!='compact':
            yield dict(base,backend='packed',selector='radix' if b.auto_selector else b.selector)
            if b.projection is not None:
                for s in ('radix','individual') if b.auto_selector or b.selector=='auto' else (b.selector,):
                    yield dict(backend='humming',refiner=b.refiner,selector=s)
            if self.native_allowed:yield dict(backend='native',refiner='native',selector='native')
        if self.compact is not None:
            for width,local in self.geoms:
                if b.head.n%width==0 and compact_columns(b.head.n,width,local)>=b.budget:
                    yield dict(backend='compact',width=width,local=local,refiner=b.refiner,selector='compact-merge')

    def valid(self,pair):
        v,i=pair
        if not bool(torch.isfinite(v).all() & ((i>=0)&(i<self.b.head.n)).all()):raise RuntimeError('unified path invalid score/ID')
        s=i.sort(dim=1).values
        if bool((s[:,1:]==s[:,:-1]).any()):raise RuntimeError('unified path duplicate IDs')

    def qualify(self,x,c):
        if c['backend']=='compact':self.compact.audit(x,c['width'],c['local'])
        for z in (x,(-x).contiguous()):self.valid(self.b.project(z,c))

    def choose(self,x,base,greedy):
        from .hybrid_backend import candidate_quality
        from .live_runtime import timed
        from .profile_large_m import graph_us
        b=self.b;m=len(x)
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('unified tuning during capture')
        cache=RouteCache(dict(self.identity,greedy_output=bool(greedy))) if self.cache_enabled else None
        options=list(self.options(m,base))
        if not options:raise RuntimeError('no valid unified route')
        # Cache stores decisions, not tensors or CUDA graphs. Audit selected
        # compact kernel each process; never trust a stale serialized pointer.
        cached=cache.read(m) if cache else None
        if cached:
            c=cached.get('selected',{})
            comparable={k:v for k,v in c.items() if k!='refiner'}
            if any(comparable=={k:v for k,v in o.items() if k!='refiner'} for o in options):
                from ..refinement import REFINERS
                if c.get('refiner') in REFINERS or c.get('backend')=='native':
                    self.qualify(x,c)
                    return c,dict(cached,cache_hit=True)
        z=(-x).contiguous();probes=[]
        for xx in (x,z):
            q=torch.nn.functional.linear(xx[:min(m,16)],b.head.fp16)
            probes.append((q.topk(min(100,b.budget,b.head.n),dim=1).indices,q.argmax(dim=1)))
        def measure(c):
            f=lambda:b.output(x,c,greedy)
            return graph_us(f,x.device,5,3) if b.graph else timed(f,x.device,repeats=5,trials=3)
        entries=[];best=None;selected=None
        for c in options:
            self.qualify(x,c)
            qa=candidate_quality(b.project(x,c),*probes[0]);qb=candidate_quality(b.project(z,c),*probes[1])
            q={k:(qa[k]+qb[k])/2 for k in qa}
            if c['backend']=='native':q['recall']=None  # only argmax is exported
            us=measure(c)
            entries.append(dict(config=c,us=us,quality=q,eligible=True))
            if best is None or us<best:best=us;selected=c
        # Stagewise refiner search, preserving all old experiments. Native is
        # already a complete projection/reduction, not a candidate refinement.
        refinement=None
        if b.auto_refiner and selected['backend']!='native':
            selected,refinement=b.tune_refiner(x,selected,greedy)
            best=measure(selected)
        rec=dict(selected=selected,selected_us=best,timing='graph' if b.graph else 'eager',
                 policy='speed_first_valid',cache_hit=False,candidates=entries,refinement=refinement,
                 synthetic_probe_rows=2*min(m,16))
        if cache:cache.write(m,rec)
        return selected,rec
