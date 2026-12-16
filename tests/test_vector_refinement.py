"""Additional coverage for vector dispatch, run partition and route statistics."""
from collections import Counter
from types import SimpleNamespace
import pytest
import torch
from swifthead.refinement import VECTOR,prepare_jobs,uses_sort
from swifthead.selection import compact_rescore
from swifthead.benchmarks.hybrid_backend import refiner_options,AUTO_REFINERS
from swifthead.benchmarks.live_runtime import LiveRuntime
from swifthead.benchmarks.live_draft import DraftGraphCounter
from swifthead.benchmarks.route_detail import route_key


def test_opt_in(monkeypatch):
    monkeypatch.delenv('SWIFTHEAD_VECTOR_REFINE',raising=False)
    assert refiner_options(4096)==AUTO_REFINERS
    monkeypatch.setenv('SWIFTHEAD_VECTOR_REFINE','1')
    assert 'vhead32x4' in refiner_options(4096)
    assert refiner_options(4095)==AUTO_REFINERS
    assert refiner_options(4096,False)==AUTO_REFINERS
    monkeypatch.setenv('SWIFTHEAD_VECTOR_REFINE','full')
    assert set(VECTOR)<=set(refiner_options(4096))


@pytest.mark.parametrize('cap',[4,8])
def test_run_head_partition(cap):
    # Mirror the device ownership rule. Include all equal, alternating runs,
    # group-boundary splits and partial final CTA. Every job has one writer.
    for ids in ([1]*35,list(range(35)),[0]*2+[1]*9+[2]+[3]*12+[4]*7):
        n=len(ids);hits=[0]*n
        for j in range(n):
            if j%cap and ids[j]==ids[j-1]:continue
            limit=min(cap-j%cap,n-j);run=1
            while run<limit and ids[j+run]==ids[j]:run+=1
            for i in range(j,j+run):hits[i]+=1
        assert hits==[1]*n


def test_vector_tail_cpu_reference():
    g=torch.Generator().manual_seed(21)
    x=torch.randn(3,136,generator=g).half();w=torch.randn(37,136,generator=g).half()
    ids=torch.tensor([[2,4,2,1,7],[4,2,7,3,3],[36,2,7,7,1]],dtype=torch.int32)
    ref=(x[:,None].float()*w[ids.long()].float()).sum(-1).half()
    for method in VECTOR:
        assert torch.equal(compact_rescore(x,w,ids,method),ref)


@pytest.mark.parametrize('method',['vraw8','vsort16','vreuse32x4','vhead16x4','vhead32x8'])
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_vector_cuda_tail(method):
    from swifthead.benchmarks.profile_refinement import graph_check
    # Offset 8-half alignment and K not divisible by vectorized warp width;
    # duplicates cross P boundaries and last CTA is partial.
    g=torch.Generator(device='cuda').manual_seed(42)
    w=torch.randn(31,136,device='cuda',dtype=torch.float16,generator=g)
    x=torch.randn(9,136,device='cuda',dtype=torch.float16,generator=g)
    ids=torch.randint(0,6,(9,13),device='cuda',dtype=torch.int32,generator=g)
    ref=(x[:,None].float()*w[ids.long()].float()).sum(-1).half()
    fn=lambda z,j:compact_rescore(z,w,j,method)
    torch.testing.assert_close(fn(x,ids),ref,atol=.04,rtol=.005)
    assert graph_check(fn,x,ids,x.device)


def test_optional_route_counts(monkeypatch):
    c={'backend':'compact','width':64,'local':1,'refiner':'vhead32x4'}
    raw={'refiner':'warp4'}
    key=route_key('draft',c)
    assert key=='draft_detail_compact-w64-l1__vhead32x4_rows'
    monkeypatch.setenv('SWIFTHEAD_DETAIL_ROUTES','1')
    gc=DraftGraphCounter('cpu');gc.prepare_details([c,raw,c]);gc.record_backend(8,c);gc.record_backend(3,raw)
    st=gc.snapshot(reset=True)
    assert st[key]==8 and st['draft_compact_rows']==8 and st[route_key('draft',raw)]==3
    assert gc.snapshot()=={}
    counts=Counter();rt=LiveRuntime(SimpleNamespace(),2,'individual','warp4',hybrid=SimpleNamespace(),counters=counts)
    rt.count_backend(c,12)
    assert counts['target_compact_rows']==12 and counts[route_key('target',c)]==12
