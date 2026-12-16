"""Reference sampling distributions; no sampling RNG or PPL required."""
import torch


def sorted_logits(z):
    return z.float().sort(dim=-1, descending=True, stable=True)


def distribution(sorted_pair, temperature, top_k, top_p):
    """Temperature -> top-k -> top-p, keeping the token crossing p.
    Stable ties use lower token ID. This is a mathematical reference, not
    a claim of bitwise equivalence to every vLLM/FlashInfer sampler.
    """
    z, ids = sorted_pair
    if temperature <= 0 or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError('invalid sampling parameters')
    if top_k:
        z = z[:, :top_k]; ids = ids[:, :top_k]
    p = (z / temperature).softmax(-1)
    if top_p < 1:
        # Exclusive cumulative probability: include crossing token.
        keep = (p.cumsum(-1) - p < top_p) & torch.isfinite(z)
        keep[:, 0] = True
        p = p.masked_fill(~keep, 0)
        p = p / p.sum(-1, keepdim=True)
    return torch.zeros_like(sorted_pair[0]).scatter_(1, ids, p)


def compare(p, q):
    """Per-token metrics. KL(P||Q) is infinite if support is missing."""
    ps, qs = p > 0, q > 0
    both = ps & qs
    missing = (ps & ~qs).any(-1)
    tiny = torch.finfo(p.dtype).tiny
    lp, lq = p.clamp_min(tiny).log(), q.clamp_min(tiny).log()
    kl = torch.where(both, p * (lp-lq), 0).sum(-1).clamp_min(0)
    kl = kl.masked_fill(missing, float('inf'))
    mid = (p+q)*.5
    lm = mid.clamp_min(tiny).log()
    js = .5*(torch.where(ps,p*(lp-lm),0).sum(-1)+torch.where(qs,q*(lq-lm),0).sum(-1))
    return dict(tv=.5*(p-q).abs().sum(-1), js=js.clamp_min(0), kl=kl,
                support_recall=both.sum(-1)/ps.sum(-1).clamp_min(1),
                support_precision=both.sum(-1)/qs.sum(-1).clamp_min(1),
                reference_mass_in_support=(p*qs).sum(-1),
                support_exact=(ps==qs).all(-1).float(),
                ref_support_size=ps.sum(-1).float(), approx_support_size=qs.sum(-1).float())


def rank_metrics(ref_ids, sorted_pair):
    z, ids = sorted_pair
    ids = ids[:, :min(100,ids.shape[-1])]
    valid = torch.isfinite(z[:, :ids.shape[-1]])
    out = {}
    for k in (1,3,10,20,50,100):
        if k > ids.shape[-1]: continue
        out[f'top{k}_overlap'] = ((ref_ids[:,:k,None]==ids[:,None,:k]) & valid[:,None,:k]).any(-1).float().mean(-1)
    return out
