"""Experimental fixed-shape compact refiners. Existing warp4 remains default.

Sorting is included in the public call. `prepare_jobs` and `run_prepared`
exist for diagnostics; they must never cache data-dependent jobs across steps.
"""
import torch

BASE_REFINERS=('warp4','warp8','individual','tiled')
SORTED_WARP={'sorted4':(1,4),'sorted8':(1,8),'reuse4':(4,4),'reuse8':(8,4),'reuse16':(16,4)}
TC={'tc16':(16,64,True),'tc32':(32,64,True),'tc16k128':(16,128,True),'tc16raw':(16,64,False)}
UNION={'union16':(16,16,64),'union32':(32,32,64)}
# lanes, jobs per subgroup, warps per CTA, sorted input
VECTOR={
    'vraw8':(8,1,4,False),'vraw16':(16,1,4,False),'vraw32':(32,1,4,False),
    'vsort8':(8,1,4,True),'vsort16':(16,1,4,True),'vsort32':(32,1,4,True),
    'vsort16w8':(16,1,8,True),'vsort32w8':(32,1,8,True),
    'vreuse16x2':(16,2,4,True),'vreuse16x4':(16,4,4,True),
    'vreuse32x2':(32,2,4,True),'vreuse32x4':(32,4,4,True),
    'vhead16x4':(16,4,4,True),'vhead32x4':(32,4,4,True),'vhead32x8':(32,8,4,True),
}
EXPERIMENTAL_REFINERS=tuple(SORTED_WARP)+tuple(TC)+tuple(UNION)+tuple(VECTOR)
REFINERS=BASE_REFINERS+EXPERIMENTAL_REFINERS


def uses_sort(method):
    return method in SORTED_WARP or method in UNION or (method in TC and TC[method][2]) or (method in VECTOR and VECTOR[method][3])


def prepare_jobs(ids,method):
    """Return flat token IDs and original job positions (row*C+column)."""
    if method not in EXPERIMENTAL_REFINERS:raise ValueError(method)
    if method in UNION:return prepare_union(ids,UNION[method][0])
    flat=ids.contiguous().view(-1).to(torch.int32)
    if uses_sort(method):
        return torch.sort(flat,dim=0)
    return flat,None


def prepare_union(ids,r):
    """Static per-row-group union plan; no nonzero/unique or device->host scalar."""
    m,c=ids.shape;g=(m+r-1)//r;l=r*c
    padded=torch.nn.functional.pad(ids.to(torch.int32),(0,0,0,g*r-m),value=-1).reshape(g,l)
    tokens,order=torch.sort(padded,dim=1)
    heads=torch.ones_like(tokens,dtype=torch.bool)
    heads[:,1:]=tokens[:,1:]!=tokens[:,:-1]
    ranks=torch.cumsum(heads,dim=1,dtype=torch.int32)-1
    counts=(ranks[:,-1]+1).contiguous()
    unique=torch.empty_like(tokens)
    if ids.is_cuda:
        import triton
        from .kernels.refine_tc import union_scatter_unique
        union_scatter_unique[(g,triton.cdiv(l,256))](tokens,ranks,unique,l,256,num_warps=4)
    else:
        # All duplicate writes have equal values; CPU reference only.
        unique.scatter_(1,ranks.long(),tokens)
    return tokens,order,ranks,unique,counts


def run_union(x,w,ids,method,prepared):
    tokens,order,ranks,unique,counts=prepared
    r,bn,bk=UNION[method];m,c=ids.shape;g,l=tokens.shape
    if not x.is_cuda:
        # Validate union/rank reconstruction and scatter semantics on CPU.
        tok=unique.gather(1,ranks.long()).flatten()
        dst=(torch.arange(g,device=x.device)[:,None]*l+order).flatten()
        keep=dst<m*c;dst=dst[keep];tok=tok[keep].long()
        v=(x[dst//c].float()*w[tok].float()).sum(1).half()
        out=torch.empty(m*c,dtype=x.dtype,device=x.device);out.scatter_(0,dst,v)
        return out.view_as(ids)
    import triton
    from .kernels.refine_tc import union_dot,union_gather
    # Only selected unique weights are read. Unused capacity is never read by gather.
    tmp=torch.empty((g,r,l),device=x.device,dtype=torch.float16)
    out=torch.empty(ids.shape,device=x.device,dtype=torch.float16)
    union_dot[(g,triton.cdiv(l,bn))](x,w,unique,counts,tmp,m,x.shape[1],w.shape[0],l,r,bn,bk,num_warps=4,num_stages=2)
    union_gather[(g,triton.cdiv(l,256))](order,ranks,tmp,out,m,c,l,r,256,num_warps=4)
    return out


def cpu_prepared(x,w,ids,prepared):
    # CPU semantic test only; never materialize this gather on the GPU.
    tokens,order=prepared
    c=ids.shape[1]
    if order is None:order=torch.arange(tokens.numel(),device=x.device)
    vals=(x[order//c].float()*w[tokens.long()].float()).sum(dim=1).to(x.dtype)
    out=torch.empty_like(vals);out.scatter_(0,order,vals)
    return out.view(ids.shape)


def run_prepared(x,w,ids,method,prepared):
    """Compute every requested pair; output in original candidate-ID order."""
    if method in UNION:return run_union(x,w,ids,method,prepared)
    tokens,order=prepared
    if not x.is_cuda:return cpu_prepared(x,w,ids,prepared)
    if method in SORTED_WARP:
        from .kernels.build import load_for_current_device
        p,warps=SORTED_WARP[method]
        ext=load_for_current_device('refine_reuse','v1',(7,0))
        return ext.refine(x,w,tokens,order,ids.shape[1],p,warps)
    if method in VECTOR:
        if x.shape[1]%8 or x.data_ptr()%16 or w.data_ptr()%16:
            raise ValueError('vector refinement requires 16-byte alignment and K divisible by 8')
        from .kernels.build import load_for_current_device
        lanes,p,warps,_=VECTOR[method]
        ext=load_for_current_device('refine_vector','v2',(7,0))
        # Empty sentinel is graph-safe and avoids generating a raw arange.
        if order is None:order=torch.empty(0,dtype=torch.int64,device=x.device)
        return ext.refine(x,w,tokens,order,ids.shape[1],lanes,p,warps,method.startswith('vhead'))
    if method in TC:
        import triton
        from .kernels.refine_tc import diagonal_dot
        p,bk,sorted_jobs=TC[method]
        out=torch.empty(ids.shape,device=x.device,dtype=torch.float16)
        jobs=ids.numel()
        diagonal_dot[(triton.cdiv(jobs,p),)](x,w,tokens,order if sorted_jobs else tokens,out,
             jobs,x.shape[1],ids.shape[1],w.shape[0],p,bk,sorted_jobs,num_warps=4,num_stages=2)
        return out
    raise ValueError(method)


def experimental_rescore(x,w,ids,method):
    if x.ndim!=2 or w.ndim!=2 or ids.ndim!=2 or len(x)!=len(ids) or x.shape[1]!=w.shape[1] or not ids.numel():
        raise ValueError('refinement geometry')
    if x.dtype!=torch.float16 or w.dtype!=torch.float16 or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError('FP16 x/w and integer candidate IDs required')
    if not (x.device==w.device==ids.device) or not w.is_contiguous():raise ValueError('device/layout mismatch')
    x=x.contiguous()
    return run_prepared(x,w,ids,method,prepare_jobs(ids,method))
