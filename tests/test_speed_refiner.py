from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from swifthead.benchmarks.hybrid_backend import HybridBackend,refiner_metrics


def test_refiner_metrics_nonexact_is_eligible():
    a=torch.tensor([[2.,1.]],dtype=torch.float16)
    b=torch.tensor([[1.,2.]],dtype=torch.float16)
    ids=torch.tensor([[1,0]])
    q=refiner_metrics((a,a),(b,b),(ids,ids))
    assert q['eligible'] and not q['bit_exact'] and q['greedy_match']==0
    assert q['top20_recall']==1 and q['max_abs']==1
    assert not refiner_metrics((a,),(torch.full_like(a,float('nan')),),(ids,))['eligible']


def test_faster_nonexact_selected_and_diagnostics_retained():
    x=torch.ones(2,2,dtype=torch.float16)
    h=NS(fp16=torch.eye(2,dtype=torch.float16),n=2)
    b=HybridBackend(h,2,'individual','auto','packed')
    b.coarse=lambda x,c:x
    a=torch.tensor([[2.,1.],[2.,1.]],dtype=torch.float16)
    b.output=lambda x,c,g:torch.tensor(1. if c['refiner']=='tiled' else 2.)
    def rescore(x,w,i,r):
        return a+0.125 if r=='tiled' else a
    with patch('torch.cuda.is_current_stream_capturing',return_value=False),patch('swifthead.selection.compact_rescore',side_effect=rescore),patch('swifthead.benchmarks.live_runtime.timed',side_effect=lambda fn,*a,**kw:float(fn())):
        config=b.choose(x)
    assert config['refiner']=='tiled'
    row=next(r for r in b.report['2']['refinement']['candidates'] if r['method']=='tiled')
    assert row['eligible'] and not row['bit_exact'] and row['max_abs']==.125
