from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from swifthead.benchmarks.hybrid_backend import HybridBackend,packed_options,quality_ok,candidate_quality
from swifthead.benchmarks.evaluate import parser
from swifthead.benchmarks.live_draft import DraftGraphCounter


def test_options():
    assert [c['rp'] for c in packed_options(1,'warp4')]==[1]
    assert [c['rp'] for c in packed_options(128,'warp4')]==[1,2,4,8]
    assert all(c['refiner']=='warp4' for c in packed_options(128,'warp4'))


def test_quality():
    ids=torch.tensor([[3,0],[1,2]])
    v=torch.tensor([[1.,2.],[3.,4.]],dtype=torch.float16)
    q=candidate_quality((v,ids),torch.tensor([[0,1],[2,1]]),torch.tensor([0,2]))
    assert q==dict(recall=.75,top1=1.)
    assert quality_ok(q,dict(recall=.746,top1=1.))
    assert not quality_ok(q,dict(recall=.74,top1=1.))
    assert not quality_ok(q,dict(recall=.80,top1=.5))


def test_packed_does_not_require_cuda_or_humming():
    b=HybridBackend(NS(),128,'individual','warp4','packed')
    x=torch.zeros(1,2)
    assert b.choose(x)==next(packed_options(1,'warp4'))
    assert b.info()['humming_bytes']==0
    assert b.draft_config(64)['route']=='auto'


def test_auto_other_architecture():
    h=NS(fp16=torch.zeros(1,1))
    with patch('torch.cuda.get_device_capability',return_value=(12,0)):
        b=HybridBackend(h,1,'individual','warp4','auto')
    assert b.projection is None and 'SM120' in b.info()['reason']


def test_auto_choice_speed_and_quality():
    # CPU mock of native reference and two candidate implementations; verify
    # choose is shape-local, and does not choose a faster degraded Humming path.
    h=NS(fp16=torch.eye(2,dtype=torch.float16),n=2)
    x=torch.tensor([[2.,1.]],dtype=torch.float16)
    def build(degrade,request='auto'):
        b=HybridBackend(h,1,'individual','warp4','packed')
        b.requested=request;b.projection=NS(bytes=1)
        def project(z,c):
            ids=z.argmax(1,keepdim=True)
            if c.get('backend')=='humming' and degrade:ids=1-ids
            return z.gather(1,ids),ids
        b.project=project
        b.output=lambda z,c,g: torch.tensor(1 if c.get('backend')=='humming' else 2)
        return b
    with patch('torch.cuda.is_current_stream_capturing',return_value=False),patch('swifthead.benchmarks.live_runtime.timed',side_effect=lambda fn,*a,**kw:float(fn())):
        b=build(False);assert b.choose(x)['backend']=='humming'
        assert b.choose(x)['backend']=='humming'
        assert b.draft_config(2)['route']=='auto'
        b=build(True);assert b.choose(x).get('backend') is None
        b=build(True,'humming');assert b.choose(x)['backend']=='humming'


def test_counter_and_cli():
    c=DraftGraphCounter('cpu');c.record_backend(3,dict(backend='humming'));c.record_backend(4,{})
    assert c.snapshot(reset=True)==dict(draft_humming_rows=3,draft_packed_rows=4)
    assert c.snapshot()=={}
    a=parser().parse_args(['--model','m','--out','o','--target-coarse-backend','auto','--draft-coarse-backend','humming'])
    assert a.target_coarse_backend=='auto' and a.draft_coarse_backend=='humming'
