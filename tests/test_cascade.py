import pytest
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
from swifthead.cascade import quantize_rows, rerank_scores, narrow
from swifthead.benchmarks.hybrid_backend import HybridBackend,AUTO_REFINERS
from swifthead.benchmarks.profile_cascade import quality,parser
from swifthead.benchmarks.evaluate import parser as eval_parser


def data(device='cpu'):
    g=torch.Generator(device=device).manual_seed(42)
    w=torch.randn(19,128,generator=g,device=device,dtype=torch.float16);w[0].zero_()
    x=torch.randn(3,128,generator=g,device=device,dtype=torch.float16)
    ids=torch.tensor([[2,1,0,3,9],[1,5,6,9,0],[9,5,1,10,11]],device=device)
    return x,w,ids


def test_int8_quantization_and_subset():
    x,w,ids=data();q,s=quantize_rows(w,chunk=3)
    assert q.dtype==torch.int8 and s.dtype==torch.float32
    assert torch.all((q.float()*s[:,None]-w.float()).abs()<=s[:,None]/2+1e-6)
    assert torch.equal(q[0],torch.zeros_like(q[0]))
    ref=(x[:,None].float()*q[ids].float()).sum(-1)*s[ids]
    assert torch.equal(rerank_scores(x,q,s,ids),ref)
    for sorted_jobs in (False,True):
        got=narrow(x,q,s,ids,2,sorted_jobs=sorted_jobs)
        assert torch.equal(got,ids.gather(1,ref.topk(2,dim=1,sorted=False).indices))
        assert narrow(x,q,s,ids,5) is ids
    with pytest.raises(ValueError):narrow(x,q,s,ids,6)


def test_metrics_and_cli():
    ids=torch.tensor([[0,2],[1,3]]);v=torch.tensor([[3.,2.],[2.,3.]],dtype=torch.float16)
    ref=torch.tensor([[0,1,2],[3,1,0]])
    z=quality(ids,v,ref,ids)
    assert z['top1cov']==z['greedy_match']==1 and z['full20']==0 and z['subset_of_initial']
    assert parser().parse_args(['--model','x','--out','y']).initial==512
    assert eval_parser().parse_args(['--model','x','--out','y','--refiner','auto']).refiner=='auto'


def test_auto_refiner_packed_path_and_fallback():
    b=HybridBackend(NS(),128,'individual','auto','packed')
    assert b.refiner=='warp4' and b.draft_config(31)['refiner']=='warp4'
    assert 'tiled' in AUTO_REFINERS and 'sorted8' in AUTO_REFINERS and 'tc32' in AUTO_REFINERS
    x=torch.zeros(2,3)
    chosen=dict(backend='packed',refiner='sorted4')
    with patch.object(b,'tune_refiner',return_value=(chosen,{})) as tune:
        assert b.choose(x)==chosen and b.choose(x)==chosen
        assert tune.call_count==1
    assert b.draft_config(2)==chosen


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('sorted_jobs',[False,True])
def test_gpu_rerank_graph(sorted_jobs):
    x,w,ids=data('cuda');q,s=quantize_rows(w)
    ref=(x[:,None].float()*q[ids].float()).sum(-1)*s[ids]
    assert torch.allclose(rerank_scores(x,q,s,ids,sorted_jobs=sorted_jobs),ref,atol=.0001,rtol=.0001)
    fn=lambda z,j:narrow(z,q,s,j,2,sorted_jobs=sorted_jobs)
    xx=x.clone();ii=ids.clone();fn(xx,ii);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fn(xx,ii)
    for z,j in [(x,ids),(-x,ids.roll(1,0))]:
        expected=fn(z,j);xx.copy_(z);ii.copy_(j);graph.replay()
        assert torch.equal(out,expected)
