"""Shared configuration, capture split and Pareto analysis (CPU-safe)."""
import csv, json, math
from pathlib import Path


def dump(path, obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'); tmp.replace(path)


def csvwrite(path, rows):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w',newline='') as f:
        if fields:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def split_indices(rows,m,train,holdout):
    # Identical to hs132_tune.search.split_indices used by v140.
    cut=(rows//2)//m*m
    nt=min(train,cut//m); nh=min(holdout,(rows-cut)//m)
    if min(nt,nh)<1: raise ValueError('insufficient disjoint capture rows')
    return [list(range(i*m,(i+1)*m)) for i in range(nt)], [list(range(cut+i*m,cut+(i+1)*m)) for i in range(nh)]


def sampling_specs(values):
    specs=[]
    for v in values:
        t,k,p=v.split(':'); t,k,p=float(t),int(k),float(p)
        if not math.isfinite(t) or t<=0 or k<0 or not 0<p<=1: raise ValueError('invalid sampling spec '+v)
        specs.append((t,k,p))
    if not specs or len(set(specs))!=len(specs): raise ValueError('empty/duplicate sampling specs')
    return specs


def coarse_configs(family,m,d):
    if family=='pop':
        routes=['pop_global']+(['pop_shared'] if d//32*40<=48*1024 else [])
        routes += [f'pop_multi{i}' for i in (2,4) if m>=i and d//32*40*i<=48*1024]
        return [(r,w,rp,4) for r in routes for w in (4,8) for rp in (1,2)]
    if family=='mma':
        return [(r,w,1,t) for r in ('mma_fp16','mma_fp16_direct') for w in (4,8) for t in (32,64,128) if t%(w*8)==0 and t//(w*8) in (1,2,4)]
    if family=='lut':return [('triton',w,1,t) for w in (4,8) for t in (2,4,8)]
    if family=='int4':return [('native',4,1,4)]
    raise ValueError(family)


def quantile(vals,q):
    z=sorted(vals); pos=(len(z)-1)*q; i=int(pos); return z[i]+(z[min(i+1,len(z)-1)]-z[i])*(pos-i)


def pareto(rows, quality, key='tv_mean'):
    """No selection or tuning on holdout: descriptive frontier only, fixed M/spec."""
    joined=[]
    by={(r['m'],r['label']):r for r in rows}
    for q in quality:
        r=by.get((q['m'],q['label']))
        if r is None: continue
        joined.append({**q,'method':r['method'],'mean_us':r['mean_us'],'topk_recall':r['topk_recall'],'top1_match':r['top1_match']})
    for r in joined:
        peers=[s for s in joined if all(s[k]==r[k] for k in ('m','temperature','top_k','top_p'))]
        r['pareto']=not any(s['mean_us']<=r['mean_us'] and s[key]<=r[key] and (s['mean_us']<r['mean_us'] or s[key]<r[key]) for s in peers)
    return joined

import hashlib,subprocess
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def gpu_snapshot():
    fields='index,uuid,name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used'
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
        return dict(fields=fields,rows=r.stdout.strip().splitlines())
    except (OSError,subprocess.SubprocessError) as e:return dict(error=str(e))


def capture(fn,device):
    import torch
    side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(2):fn()
    torch.cuda.current_stream(device).wait_stream(side);torch.cuda.synchronize(device)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):y=fn()
    return g,y

