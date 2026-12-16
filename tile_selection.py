"""Static-shape hierarchical candidate selection. No host/device sync in decode."""
import re
import torch

LOCAL_METHODS = ('local4096x32','local4096x64','local8192x32','local8192x64','local16384x64')
SELECTORS = ('auto','individual','radix','flash','flashgraph','flashgraph8192','flashgraph4096','tune','tune-local',*LOCAL_METHODS)


def local_geometry(method):
    match = re.fullmatch(r'local([1-9][0-9]*)x([1-9][0-9]*)', method)
    if not match: raise ValueError(f'unknown tile selector {method}')
    width, cap = map(int, match.groups())
    if cap > width: raise ValueError('local cap exceeds tile width')
    return width, cap


def valid_slots(n,width,cap):
    return (n//width)*cap+min(n%width,cap)


def merge(values, ids, k):
    """Scores are finite for valid IDs; invalid padding is -inf/-1."""
    pos=values.topk(k,dim=-1,sorted=False).indices
    return ids.gather(-1,pos).to(torch.int32).contiguous()


def tile_candidates(logits,k,vocab,width,cap):
    if not 0<vocab<=logits.shape[1] or not 0<k<=vocab or not 0<cap<=width:
        raise ValueError('invalid tile geometry')
    if valid_slots(vocab,width,cap)<k: raise ValueError('insufficient local candidates for requested K')
    m=len(logits); full=vocab//width; vs=[]; ii=[]
    if full:
        q=logits[:,:full*width].reshape(m,full,width)
        v,i=q.topk(cap,dim=-1,sorted=False)
        offset=torch.arange(full,device=q.device,dtype=torch.int32)*width
        vs.append(v.reshape(m,-1));ii.append((i.to(torch.int32)+offset[None,:,None]).reshape(m,-1))
    if vocab%width:
        v,i=logits[:,full*width:vocab].topk(min(cap,vocab%width),dim=-1,sorted=False)
        vs.append(v);ii.append(i.to(torch.int32)+full*width)
    return merge(torch.cat(vs,dim=-1),torch.cat(ii,dim=-1),k)


def options(n,k,*,local=False,flash=False):
    yield 'individual'; yield 'radix'
    if flash:yield flash
    if local:
        for method in LOCAL_METHODS:
            width,cap=local_geometry(method)
            if width<n and valid_slots(n,width,cap)>=k:yield method


def flashgraph_ids(logits,k,vocab):
    # Explicit opt-in. Do not silently downgrade or retry a failed CUDA capture.
    # Only builds exposing the documented graph-safe option are accepted.
    import inspect
    from flashinfer import top_k
    if 'dsa_graph_safe' not in inspect.signature(top_k).parameters:
        raise RuntimeError('installed FlashInfer top_k does not expose dsa_graph_safe; benchmark flash in eager mode')
    _,ids=top_k(logits[:,:vocab].contiguous(),k,dsa_graph_safe=True)
    return ids.contiguous()


def flashgraph_shard_ids(logits,k,vocab,width=8192):
    """Graph-safe FlashInfer on small CUB segments (SM89 experiment).

    Keep min(k, shard width) from *each* segment, then merge globally.
    No approximate local quota; only ties may differ from global TopK.
    A non-contiguous vocabulary prefix may require a full-size copy.
    """
    import inspect
    from flashinfer import top_k
    if 'dsa_graph_safe' not in inspect.signature(top_k).parameters:
        raise RuntimeError('installed FlashInfer does not expose dsa_graph_safe')
    if not 0<k<=vocab<=logits.shape[1] or not 0<width<=8192:
        raise ValueError('invalid FlashInfer shard geometry')
    m=logits.shape[0];full,tail=divmod(vocab,width);vs=[];ii=[]
    if full:
        q=logits[:,:full*width].contiguous().view(m*full,width)
        cap=min(k,width)
        v,i=top_k(q,cap,sorted=False,deterministic=False,dsa_graph_safe=True)
        offset=torch.arange(full,device=q.device,dtype=torch.int32)*width
        vs.append(v.reshape(m,-1))
        ii.append((i.reshape(m,full,cap).to(torch.int32)+offset[None,:,None]).reshape(m,-1))
    if tail:
        q=logits[:,full*width:vocab].contiguous()
        v,i=top_k(q,min(k,tail),sorted=False,deterministic=False,dsa_graph_safe=True)
        vs.append(v);ii.append(i.to(torch.int32)+full*width)
    return merge(torch.cat(vs,dim=-1),torch.cat(ii,dim=-1),k)
