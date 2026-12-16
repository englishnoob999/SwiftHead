import pytest
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
from swifthead.tile_selection import tile_candidates,valid_slots,options,merge,local_geometry
from swifthead.selection import candidate_ids
from swifthead.benchmarks.hybrid_backend import HybridBackend
from swifthead.benchmarks.profile_selector import checked,overlap,parser


def test_exact_when_local_cap_ge_k_and_tail():
    q=torch.randn(3,73,generator=torch.Generator().manual_seed(9))
    q[:,71:]=10000
    ids=tile_candidates(q,5,71,16,5)
    assert ids.dtype==torch.int32
    assert overlap(ids,q[:,:71].topk(5).indices)==1
    assert checked(ids,71,5) is ids
    assert valid_slots(71,16,5)==25


def test_local_approximation_cluster_and_tail():
    q=torch.arange(11,dtype=torch.float32).reshape(1,-1)
    ids=tile_candidates(q,3,11,4,1)
    assert set(ids[0].tolist())=={3,7,10}
    assert overlap(ids,q.topk(3).indices)<1
    with pytest.raises(ValueError,match='insufficient'):tile_candidates(q,4,11,4,1)
    with pytest.raises(ValueError):local_geometry('local4x5')


def test_invalid_padding_never_selected():
    vals=torch.tensor([[2.,-float('inf'),1.,3.]])
    ids=torch.tensor([[0,-1,2,5]],dtype=torch.int32)
    assert set(merge(vals,ids,3)[0].tolist())=={0,2,5}
    with pytest.raises(RuntimeError):checked(ids,6,4)
    with pytest.raises(RuntimeError):checked(torch.tensor([[1,1]]),6,2)


def test_policy_keeps_existing_auto_and_untuned_fallback():
    q=torch.randn(2,80)
    assert overlap(candidate_ids(q,10,80,'tune'),candidate_ids(q,10,80,'individual'))==1
    assert list(options(32000,1024,local=True))==['individual','radix']
    assert 'local4096x32' in list(options(32000,128,local=True))
    assert 'flashgraph' in list(options(32000,128,flash='flashgraph'))
    assert parser().parse_args(['--model','m','--out','o']).candidates==128


def test_tune_selector_speed_first_without_quality_gate():
    h=NS(n=2,fp16=torch.eye(2,dtype=torch.float16))
    x=torch.tensor([[2.,1.]],dtype=torch.float16)
    b=HybridBackend(h,1,'tune','warp4','packed')
    def project(z,c):
        i=z.argmax(1,keepdim=True)
        if c.get('selector')=='radix':i=1-i
        return z.gather(1,i),i
    b.project=project
    b.output=lambda z,c,g:torch.tensor(1. if c.get('selector')=='radix' else 2.)
    with patch('torch.cuda.is_current_stream_capturing',return_value=False),patch('swifthead.benchmarks.live_runtime.timed',side_effect=lambda fn,*a,**kw:float(fn())):
        c=b.choose(x)
    assert c['selector']=='radix'
    assert b.report['1']['selection']['candidates'][1]['quality']['top1']==0
    assert b.selected_selector(b.draft_config(2))=='individual'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('bits',[1.,2.,3.])
def test_fused_mma_matches_local_scores_and_graph(bits):
    if torch.cuda.get_device_capability()<(8,0):pytest.skip('SM80 required')
    from swifthead.head import SwiftHead
    from swifthead.coarse_local import packed_mma_local
    from swifthead.benchmarks.profile_selector import graph_audit
    w=torch.randn((101,128),device='cuda',dtype=torch.float16)
    h=SwiftHead(w,bits=bits,iters=2);x=torch.randn((17,128),device='cuda',dtype=torch.float16)
    f=lambda z:packed_mma_local(h,z,6,nw=4,rp=1,local=2)
    q=h.coarse(x,route='mma_fp16',warps=4,rp=1,tile=128)
    expected=tile_candidates(q,6,h.n,32,2)
    # FP16 ties may change IDs; compare selected coarse scores instead.
    got=checked(f(x),h.n,6)
    assert torch.equal(q.gather(1,expected.long()).sort(1).values,q.gather(1,got.long()).sort(1).values)
    assert graph_audit(f,x,h.n,6)==1


def test_load_reduced_eagle_vocab(tmp_path):
    import json
    from safetensors.torch import save_file
    from swifthead.benchmarks.profile_selector import load_selector_weight
    cfg={'draft_vocab_size':17,'transformer_layer_config':{'hidden_size':32,'vocab_size':50}}
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    w=torch.randn(17,32,dtype=torch.bfloat16)
    save_file({'lm_head.weight':w},str(tmp_path/'model.safetensors'))
    got,_,key=load_selector_weight(str(tmp_path),'cpu')
    assert key=='lm_head.weight' and torch.equal(got,w.half())


@pytest.mark.parametrize('n,vocab,k,width',[(73,71,5,16),(64,64,7,16),(8,7,7,16),(33,33,20,16)])
def test_flashgraph_shards_mock(n,vocab,k,width):
    import sys
    from swifthead.tile_selection import flashgraph_shard_ids
    q=torch.randn(3,n,generator=torch.Generator().manual_seed(42))
    q[:,vocab:]=10000
    calls=[]
    def fake_top_k(q,k,*,sorted=False,deterministic=False,dsa_graph_safe=False):
        assert q.is_contiguous() and q.shape[1]<=width
        assert dsa_graph_safe and not sorted and not deterministic
        calls.append(q.shape)
        return q.topk(k,dim=-1,sorted=False)
    with patch.dict(sys.modules,{'flashinfer':NS(top_k=fake_top_k)}):
        got=flashgraph_shard_ids(q,k,vocab,width)
    assert calls and checked(got,vocab,k) is got
    assert overlap(got,q[:,:vocab].topk(k).indices)==1


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_flashgraph_shards_gpu():
    from swifthead.benchmarks.profile_selector import graph_audit
    q=torch.randn((4,151936),device='cuda',dtype=torch.float16)
    f=lambda z:candidate_ids(z,128,z.shape[1],'flashgraph8192')
    try: got=f(q)
    except (ImportError,NotImplementedError) as e:pytest.skip(str(e))
    ref=q.topk(128,dim=-1).values.sort(dim=-1).values
    assert torch.equal(q.gather(1,checked(got,q.shape[1],128).long()).sort(dim=-1).values,ref)
    assert graph_audit(f,q,q.shape[1],128)>.99
