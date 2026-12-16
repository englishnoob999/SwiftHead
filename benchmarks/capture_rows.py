"""Account for the separate sampling row in hidden-only prefill evaluation.
Do not infer token ordering, discard nonidentical rows or accept a shortage.
"""
import torch


def account_request(parts, expected, request_index, policy='dedup-or-keep'):
    if policy not in ('dedup-or-keep','strict','keep'):
        raise ValueError('unknown extra-row policy')
    sizes=[]; hs=[]; width=None
    for path in parts:
        obj=torch.load(path,map_location='cpu',weights_only=True)
        h=obj['hidden']
        if obj['request_index']!=request_index or h.ndim!=2 or h.dtype!=torch.float16 or not len(h) or not torch.isfinite(h).all():
            raise RuntimeError(f'invalid capture part: {path}')
        if width is not None and width!=h.shape[1]:raise RuntimeError('inconsistent hidden width')
        width=h.shape[1];hs.append(h);sizes.append(len(h))
    observed=sum(sizes)
    info=dict(request_index=request_index,expected_rows=expected,observed_rows=observed,part_rows=sizes,duplicate=None)
    selected=list(parts)
    if observed==expected:
        info['status']='expected_count'
    elif observed==expected+1:
        info['status']='extra_row_retained'
        if policy!='keep':
            # Sampling commonly appears as its own M=1 invocation. Only omit
            # a singleton if an entire bit-identical row exists in another part.
            for i,h in enumerate(hs):
                if len(h)!=1:continue
                for j,other in enumerate(hs):
                    if i==j:continue
                    match=(other.view(torch.int16)==h.view(torch.int16)).all(dim=1).nonzero().flatten()
                    if len(match):
                        info['duplicate']=dict(omitted_file=parts[i].name,matching_file=parts[j].name,matching_row=int(match[0]))
                        selected.pop(i);info['status']='bit_identical_singleton_omitted';break
                if info['duplicate'] is not None:break
        if policy=='strict' and info['duplicate'] is None:
            raise RuntimeError(f'extra row not verified as bit-identical singleton: {info}')
    else:
        raise RuntimeError(f'prompt-logprobs capture incomplete or unexpected excess: {info}')
    info['saved_rows']=observed-int(info['duplicate'] is not None)
    return selected,info
