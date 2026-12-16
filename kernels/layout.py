"""Offline MMA B-fragment layout, no expansion of the entire W matrix.
One uint32 per lane packs 8 successive K16 fragments (4 bits each).
"""
import torch

def pack_part(p, k, bits, chunk_rows=4096):
    if chunk_rows<=0 or chunk_rows%8 or k%32 or p.shape[0]%8 or p.shape[1]!=bits*k//8 or bits not in (1,2,3):raise ValueError('bad part')
    n=p.shape[0];steps=k//16;blocks=(steps+7)//8
    out=torch.empty((n//8,blocks*bits,32),dtype=torch.int32,device=p.device)
    shift=torch.arange(0,8,2,device=p.device,dtype=torch.int32)
    shifts=torch.arange(0,32,4,device=p.device,dtype=torch.int32)
    for start in range(0,n,chunk_rows):
        stop=min(start+chunk_rows,n);v=p[start:stop].reshape(-1,8,bits,steps,2).permute(0,3,2,1,4).int()
        a=(v[...,0,None]>>shift)&3;b=(v[...,1,None]>>shift)&3
        nib=(a|(b<<2)).reshape(-1,steps,bits,32)
        if steps%8:nib=torch.nn.functional.pad(nib,(0,0,0,0,0,8-steps%8))
        words=(nib.reshape(-1,blocks,8,bits,32)<<shifts[None,None,:,None,None]).sum(dim=2,dtype=torch.int32)
        out[start//8:stop//8]=words.reshape(-1,blocks*bits,32)
    return out

def pack_head(h):
    parts=[];off=0
    for k,b in zip(h.ks,h.bs):
        size=k*b//8;parts.append(pack_part(h.packed[:,off:off+size],k,b));off+=size
    return torch.cat(parts,1).contiguous()
