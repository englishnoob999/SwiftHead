"""Generate HS063-compatible weight-only assets from a local checkpoint."""
import argparse,json,hashlib
from pathlib import Path
import torch
from .head import SwiftHead
from .quantization import METHODS, SUPPORTED_BITS, DEFAULT_BITS, bit_partition

def resolve_model(model):
    """Resolve a local checkpoint or Hub cache directly, without network access.

    Hub snapshots are often intentionally partial: README.md, .gitattributes,
    and other files unrelated to inference need not be cached. The actual
    model loader checks the files it consumes.
    """
    import re
    raw = str(model)
    path = Path(raw).expanduser()
    if path.is_dir():
        resolved = path.absolute()
    else:
        if path.exists() or path.is_absolute() or raw.startswith(('./', '../', '~')):
            raise FileNotFoundError(
                f"Model directory not found: {path}. Mount the directory or use a "
                "cached Hub repo ID, e.g. JunHowie/Qwen3-8B-GPTQ-Int4."
            )
        from huggingface_hub import constants
        from huggingface_hub.utils import validate_repo_id
        from huggingface_hub.errors import HFValidationError
        try:
            validate_repo_id(raw)
        except HFValidationError as exc:
            raise ValueError(f"Invalid model repo ID or local directory: {raw}") from exc
        cache = Path(constants.HF_HUB_CACHE).expanduser().absolute()
        repo = cache / ('models--' + raw.replace('/', '--'))
        snapshots = repo / 'snapshots'
        ref = repo / 'refs' / 'main'
        if ref.is_file():
            commit = ref.read_text().strip()
            if not re.fullmatch(r'[0-9a-f]{40}', commit):
                raise ValueError(f"Invalid cached main commit in {ref}: {commit!r}")
            resolved = snapshots / commit
            if not resolved.is_dir():
                raise FileNotFoundError(f"Cached main snapshot missing: {resolved}. "
                                        "No model download was attempted.")
        else:
            # A cache populated using a commit hash may have no refs/main.
            choices = sorted(p for p in snapshots.iterdir()
                             if p.is_dir() and re.fullmatch(r'[0-9a-f]{40}', p.name)) if snapshots.is_dir() else []
            if len(choices) > 1:
                raise ValueError(f"Multiple cached snapshots for {raw!r} without refs/main. "
                                 f"Specify an exact snapshot path under {snapshots}.")
            if not choices:
                raise FileNotFoundError(f"Model {raw!r} not found in Hugging Face cache {cache}. "
                                        "Check HF_CACHE_DIR and the repo ID. No model download was attempted.")
            resolved = choices[0]
    if not (resolved / 'config.json').is_file():
        raise FileNotFoundError(f"Missing config.json in model snapshot: {resolved}. "
                                "Check the local file and its cache blob.")
    return resolved

def load_model(model,device='cuda'):
    from safetensors import safe_open
    model=resolve_model(model)
    cfg=json.loads((model/'config.json').read_text());cfg=cfg.get('text_config',cfg);v=int(cfg['vocab_size']);key='lm_head.weight'
    index=model/'model.safetensors.index.json'
    if index.is_symlink() and not index.is_file():
        raise FileNotFoundError(f'Missing cache blob for {index}')
    if index.is_file():
        weight_map=json.loads(index.read_text())['weight_map']
        if key not in weight_map:raise ValueError('checkpoint must contain explicit unquantized lm_head.weight')
        file=weight_map[key]
    else:
        file='model.safetensors'
    if not (model/file).is_file():
        raise FileNotFoundError(f'Missing LM Head weight shard: {model/file}. Check the local file and its cache blob.')
    digest=hashlib.sha256()
    with safe_open(str(model/file),framework='pt',device='cpu') as f:
        if key not in f.keys():raise ValueError('checkpoint must contain explicit unquantized lm_head.weight')
        view=f.get_slice(key);n,k=view.get_shape();w=torch.empty((n,k),dtype=torch.float16,device=device)
        if n<v or k!=int(cfg['hidden_size']):raise ValueError('checkpoint/config shape mismatch')
        for lo in range(0,n,4096):
            z=view[lo:lo+4096].half().contiguous();digest.update(z.numpy().tobytes());w[lo:lo+len(z)].copy_(z)
    return w,dict(n=n,k=k,vocab=v,dtype='torch.float16',sha256_fp16=digest.hexdigest())

def norm_importance(gamma, exponent=2):
    # RMSNorm-scale proxy, not empirical activation covariance. Normalize mean
    # to 1 (global scaling does not affect weighted least squares).
    if exponent not in (0,1,2,3,4):raise ValueError('invalid norm exponent')
    gamma=gamma.detach().float().abs()
    if gamma.ndim!=1 or not torch.isfinite(gamma).all() or not bool(gamma.max()>0):
        raise ValueError('invalid final norm scale')
    # Floor relative to max to keep the ALS positive-weight contract.
    imp=(gamma/gamma.max()).pow(exponent).clamp_min(1e-8)
    return imp/imp.mean()


def load_norm_importance(model,k,device,exponent=2):
    from safetensors import safe_open
    model=resolve_model(model);cfg=json.loads((model/'config.json').read_text())
    # Qwen3 and Llama use model.norm.weight directly. Do not silently
    # substitute uniform weights for an unsupported architecture.
    if cfg.get('model_type') not in ('qwen3','llama','qwen2','mistral'):
        raise ValueError('RMSNorm proxy not implemented for this model_type')
    key='model.norm.weight';index=model/'model.safetensors.index.json'
    filename=json.loads(index.read_text())['weight_map'][key] if index.is_file() else 'model.safetensors'
    with safe_open(str(model/filename),framework='pt',device='cpu') as f:
        gamma=f.get_tensor(key).half().contiguous()
    if gamma.shape!=(k,):raise ValueError('final norm shape mismatch')
    digest=hashlib.sha256(gamma.numpy().tobytes()).hexdigest()
    return norm_importance(gamma.to(device),exponent),digest


def save_asset(h,meta,out,method,fraction,iters,*,importance_mode='uniform',norm_sha=None,loss_p=2,norm_q=2,alloc_q=None):
    h.prepare_mma()
    # Persist the actual layout, not a hard-coded 25% fraction.
    actual_fraction=h.weight_bits-1
    if len(h.bs)==2 and fraction is not None and fraction!=actual_fraction:
        raise ValueError('asset fraction does not match head bit partition')
    fraction=actual_fraction
    attrs={k:getattr(h,k) for k in ('spec','n','k','rotation','rank','g','ks','bs','kt','nb','np','group_sizes')}
    # Compatibility key: explicitly declares no calibration, not fabricated sources.
    asset=dict(version=1,meta=meta,attrs=attrs,buffers={k:t.cpu() for k,t in h.named_buffers() if k!='fp16'},calibration=dict(data_free=True,method=method,fraction=fraction,iters=iters,sources=[],importance=importance_mode,norm_sha256=norm_sha,loss_p=loss_p,norm_q=norm_q,alloc_q=norm_q if alloc_q is None else alloc_q))
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    tmp=out.with_suffix(out.suffix+'.tmp');torch.save(asset,tmp);tmp.replace(out)


def load_asset(w,meta,path):
    """Restore a supported weight-only asset, including legacy v065 1.25-bit."""
    import torch
    a=torch.load(path,map_location='cpu',weights_only=True)
    if a['version']!=1 or any(a['meta'][k]!=meta[k] for k in ('n','k','vocab','sha256_fp16')): raise ValueError('v065 asset/capture identity mismatch')
    at=a['attrs']; n,d=w.shape
    cal=a.get("calibration",{})
    if cal.get("data_free") is not True or cal.get("sources")!=[]:raise ValueError("only weight-only assets supported")
    if n!=meta['vocab'] or (at['n'],at['k'])!=(n,d) or at['g']!=1 or at['rank'] or at['rotation'] or list(at['group_sizes'])!=[n]: raise ValueError('unsupported mixed geometry')
    bs,ks=tuple(at['bs']),tuple(at['ks'])
    if bs not in ((1,2),(1,),(2,),(3,)) or len(bs)!=len(ks) or sum(ks)!=d or any(k<=0 or k%32 for k in ks):raise ValueError('invalid or retired bit partition')
    bits=sum(k*b for k,b in zip(ks,bs))/d
    if (ks,bs)!=bit_partition(d,bits):raise ValueError('invalid mixed geometry')
    if bs==(1,2):
        fraction=bits-1
        if cal.get('fraction')!=fraction or at['spec']!=f'mixed:{fraction}':raise ValueError('invalid mixed partition')
    elif at['spec']!=f'dual{int(bits)}':raise ValueError('invalid uniform partition')
    # Older pure 1/2-bit assets stored fraction=.25; geometry is authoritative.
    if at['np']!=(n+31)//32*32 or at['kt']!=d or at['nb']!=sum(k*b//8 for k,b in zip(ks,bs)):raise ValueError('invalid packed geometry')
    expected={'packed','scales','beta','mapping','rowgroup','indices'} | ({'packed_mma'} if max(at['bs'])<=3 else set())
    if set(a['buffers'])!=expected: raise ValueError('unexpected v065 buffers')
    h=SwiftHead.__new__(SwiftHead); torch.nn.Module.__init__(h)
    for k in ('spec','n','k','rotation','rank','g','ks','bs','kt','nb','np','group_sizes'):setattr(h,k,at[k])
    for k,v in a['buffers'].items(): h.register_buffer(k,v.to(w.device).contiguous(),persistent=False)
    h.register_buffer('fp16',w.detach(),persistent=False)
    if not torch.equal(h.indices.long().sort().values,torch.arange(d,device=w.device)) or not torch.equal(h.mapping[:n].long(),torch.arange(n,device=w.device)): raise ValueError('invalid channel or vocab permutation')
    if h.packed.shape!=(h.np,h.nb) or h.scales.shape!=(h.np,2) or h.beta.shape!=(1,d) or h.packed.dtype!=torch.uint8 or (hasattr(h,'packed_mma') and h.packed_mma.dtype!=torch.int32): raise ValueError('invalid packed layout')
    if h.mapping.shape!=(h.np,) or h.indices.shape!=(d,) or h.rowgroup.shape!=(h.np//32,) or any(t.dtype!=torch.int32 for t in (h.mapping,h.indices,h.rowgroup)) or bool((h.mapping[n:]!=-1).any()) or bool(h.rowgroup.any()):raise ValueError('invalid mapping')
    if h.scales.dtype!=torch.float16 or h.beta.dtype!=torch.float16 or not bool(torch.isfinite(h.scales).all() and torch.isfinite(h.beta).all()):raise ValueError('invalid scales')
    if hasattr(h,'packed_mma') and h.packed_mma.shape!=(h.np//8,sum(((k+127)//128)*b for k,b in zip(ks,bs)),32):raise ValueError('invalid MMA layout')
    return h


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description='Fit and save a weight-only SwiftHead asset');p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--bits',type=float,choices=SUPPORTED_BITS,default=DEFAULT_BITS);p.add_argument('--method',choices=METHODS,default='residual');p.add_argument('--iters',type=int,default=6);p.add_argument('--device',default='cuda');p.add_argument('--importance',choices=['uniform','rmsnorm'],default='uniform')
    p.add_argument('--loss-p',type=int,choices=[2,3,4],default=2)
    p.add_argument('--norm-q',type=int,choices=range(5),default=2)
    p.add_argument('--alloc-q',type=int,choices=range(5),default=None)
    a=p.parse_args()
    if a.alloc_q is None:a.alloc_q=a.norm_q
    if a.importance=='uniform' and (a.norm_q!=2 or a.alloc_q!=2):p.error('use --importance rmsnorm for exponent controls')
    w,meta=load_model(a.model,a.device)
    imp,norm_sha=load_norm_importance(a.model,w.shape[1],w.device,a.norm_q) if a.importance=='rmsnorm' else (None,None)
    alloc=load_norm_importance(a.model,w.shape[1],w.device,a.alloc_q)[0] if a.importance=='rmsnorm' and a.alloc_q!=a.norm_q else imp
    h=SwiftHead(w,a.bits,iters=a.iters,method=a.method,importance=imp,allocation_importance=alloc,loss_p=a.loss_p)
    save_asset(h,meta,a.out,a.method,None,a.iters,importance_mode=a.importance,norm_sha=norm_sha,loss_p=a.loss_p,norm_q=a.norm_q,alloc_q=a.alloc_q)
    print('saved',a.out,'weight bits',h.weight_bits,'importance',a.importance)
if __name__=='__main__':main()
