"""Independent balanced spherical k-means (FlashHead paper section 3.1)."""
import torch
import torch.nn.functional as F

@torch.inference_mode()
def assign_balanced(x, centers, size, batch=2048):
    n,c=len(x),len(centers)
    if n!=c*size: raise ValueError('vocabulary must divide evenly')
    remaining=torch.arange(n,device=x.device)
    capacity=torch.full((c,),size,device=x.device,dtype=torch.long)
    assignment=torch.full((n,),-1,device=x.device,dtype=torch.long)
    # Each pass assigns the best eligible centroid, keeping its highest similarity
    # members up to remaining capacity. Overflow is reconsidered next pass.
    while remaining.numel():
        vals=[]; ids=[]
        eligible=capacity>0
        for rr in remaining.split(batch):
            s=x[rr]@centers.T
            s.masked_fill_(~eligible[None,:],-torch.inf)
            v,i=s.max(1); vals.append(v);ids.append(i)
        v=torch.cat(vals); i=torch.cat(ids)
        order=v.argsort(descending=True,stable=True)
        order=order[i[order].argsort(stable=True)]
        ii=i[order]; ar=torch.arange(len(ii),device=x.device)
        first=torch.ones_like(ii,dtype=torch.bool);first[1:]=ii[1:]!=ii[:-1]
        rank=ar-torch.cummax(torch.where(first,ar,0),0).values
        keep=rank<capacity[ii]; chosen=order[keep]
        assignment[remaining[chosen]]=i[chosen]
        capacity-=torch.bincount(i[chosen],minlength=c)
        remaining=remaining[order[~keep]]
    return assignment

@torch.inference_mode()
def fit(w,size=16,iters=10,batch=2048,seed=46,verbose=False):
    n,d=w.shape
    if size<1 or n%size or iters<1 or batch<1:raise ValueError('invalid size/iterations/batch')
    c=n//size
    # Normalize input once; half precision similarity on GPU, FP32 means.
    x=torch.empty_like(w)
    for j in range(0,n,batch):x[j:j+batch]=F.normalize(w[j:j+batch].float(),dim=1).to(w.dtype)
    gen=torch.Generator(device='cpu').manual_seed(seed)
    centers=x[torch.randperm(n,generator=gen)[:c].to(w.device)].clone()
    prev=None
    for step in range(iters):
        ids=assign_balanced(x,centers,size,batch)
        sums=torch.zeros((c,d),device=w.device,dtype=torch.float32)
        for j in range(0,n,batch):sums.index_add_(0,ids[j:j+batch],x[j:j+batch].float())
        centers=F.normalize(sums,dim=1).to(w.dtype)
        changed=1.0 if prev is None else float((ids!=prev).float().mean())
        if verbose:print(f'iteration {step+1}/{iters}: changed={changed:.6f}',flush=True)
        if changed==0:break
        prev=ids
    mapping=ids.argsort(stable=True).reshape(c,size)
    assert torch.equal(torch.bincount(ids,minlength=c),torch.full((c,),size,device=w.device,dtype=torch.long))
    return centers.contiguous(),mapping.contiguous()

from pathlib import Path
@torch.inference_mode()
def get_flash(w,identity,size,iters,seed,cache,explicit=None):
    n,d=w.shape
    if n%size:raise ValueError('balanced FlashHead size must divide vocabulary')
    cache.mkdir(parents=True,exist_ok=True);f=explicit or cache/f'flash_b{size}_i{iters}_s{seed}_{identity[:16]}.pt'
    if f.exists():
        z=torch.load(f,map_location='cpu',weights_only=True)
        if z.get('sha256_fp16')!=identity or z.get('vocab')!=n:raise ValueError('FlashHead asset identity mismatch')
        c,m=z['centroids'],z['mapping']
    elif explicit:raise FileNotFoundError(f)
    else:
        c,m=fit(w,size,iters,1024,seed,True);tmp=f.with_suffix('.tmp');torch.save(dict(centroids=c.cpu(),mapping=m.cpu(),sha256_fp16=identity,vocab=n,size=size,iters=iters,seed=seed),tmp);tmp.replace(f)
    if m.shape!=(n//size,size) or c.shape!=(n//size,d) or not torch.equal(m.flatten().cpu().sort().values,torch.arange(n)):raise ValueError('invalid balanced asset')
    return c.to(w.device,w.dtype).contiguous(),m.to(w.device,torch.long).contiguous(),str(f)

