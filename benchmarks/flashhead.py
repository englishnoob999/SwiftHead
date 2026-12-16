import torch
import torch.nn.functional as F
def compact_result(vals,ids,outk,n):
    if ids.ndim==1:ids=ids[None,:].expand(vals.shape[0],-1)
    if outk==1:
        v=vals.amax(1,keepdim=True)
        i=torch.where((vals==v)&(ids>=0)&(ids<n),ids,n).amin(1,keepdim=True).long()
        return v,i
    v,j=vals.topk(outk,dim=1);return v,ids.gather(1,j).long()


class FlashIndex:
    def __init__(self,w,centers,mapping,precision):
        self.w=w;self.n,self.d=w.shape;self.c,self.size=mapping.shape;self.map=mapping;self.perm=mapping.flatten();self.packed=w.index_select(0,self.perm).contiguous()
        self.centers=F.normalize(centers.float(),dim=1).to(w.dtype).contiguous();self.precision=precision;self.quant=None
        if precision=='int4':
            from ..native import NativeQuantHead as QuantHead
            self.quant=QuantHead(F.pad(self.centers,(0,0,0,(-self.c)%128)).contiguous(),self.c,0,128)
    def select(self,x,p):
        z=F.linear(x,self.centers) if self.quant is None else self.quant(x,0)[:,:self.c]
        return z.topk(p,dim=1,sorted=False).indices.contiguous()

