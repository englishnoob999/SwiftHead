"""Optional Humming native projection (4-bit extracted from v046)."""
import os
import torch
class NativeQuantHead(torch.nn.Module):
    def __init__(self,w,vocab,topk=128,group=128,bits=4):
        super().__init__()
        from humming.layer import HummingLayer
        if w.ndim!=2 or w.dtype!=torch.float16 or not w.is_cuda or not w.is_contiguous():
            raise ValueError('requires contiguous CUDA FP16 head')
        self.n,self.k=w.shape; self.vocab=int(vocab); self.topk=int(topk)
        if not 0<self.vocab<=self.n or not 0<=self.topk<=self.vocab or self.k%group:raise ValueError('head config')
        if bits not in (2,3,4):raise ValueError('native bits')
        self.q=HummingLayer(shape_n=self.n,shape_k=self.k,weight_config={'dtype':f'int{bits}','group_size':group},torch_dtype=torch.float16).to(w.device)
        # Quantize bounded row chunks using the same Humming schema as
        # HummingLayer.load_from_unquantized. Avoid full-head FP32 temporaries.
        chunk=int(os.getenv("SWIFTHEAD_HEAD_CHUNK","4096"))
        if chunk<128:raise ValueError("SWIFTHEAD_HEAD_CHUNK must be >=128")
        schema=self.q.weight_schema
        with torch.no_grad():
            for start in range(0,self.n,chunk):
                stop=min(start+chunk,self.n)
                tensors=schema.quant_tensor(w[start:stop].detach(),schema,torch.float16)
                if set(tensors)!={"weight","weight_scale"}:raise RuntimeError("unexpected Humming INT4 quantization schema")
                for name,tensor in tensors.items():
                    target=getattr(self.q,name)[start:stop]
                    if tensor.shape!=target.shape or tensor.dtype!=target.dtype:raise RuntimeError("unexpected Humming packed layout")
                    target.copy_(tensor)
                del tensors
        self.q.transform()
        # Original Parameter remains on lm_head. A reference, not a second FP16 copy.
        self.register_buffer('fp16',w.detach(),persistent=False)
    def coarse(self,x,*config):return self.q(x)
    def forward(self,x,topk=None):
        from .selection import rescore
        return rescore(x,self.q(x),self.fp16,self.topk if topk is None else topk,self.vocab,'individual')

    def candidates(self,x,candidates=512,*,selector='individual',refiner='warp4'):
        from .selection import candidate_ids,compact_rescore
        if not 0<candidates<=self.vocab:raise ValueError('invalid candidate budget')
        x=x.contiguous();ids=candidate_ids(self.coarse(x),candidates,self.vocab,selector)
        return compact_rescore(x,self.fp16,ids,refiner),ids
    def sample(self,x,candidates=512,*,top_k=20,top_p=.95,temperature=.6,uniform=None,**config):
        from .sampler import sample_candidates
        if top_k>candidates:raise ValueError('sampling top_k exceeds candidate budget')
        values,ids=self.candidates(x,candidates,**config)
        return sample_candidates(values,ids,top_k=top_k,top_p=top_p,temperature=temperature,uniform=uniform)
