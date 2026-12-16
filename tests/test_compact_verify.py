import random
from types import SimpleNamespace as NS
import pytest
import torch
from swifthead.benchmarks.compact_verify import compact_argmax,prefix_verify,audit_equal,eligible
from swifthead.benchmarks.live_candidates import verifier_logits
from swifthead.benchmarks.evaluate import parser

def test_tie_and_dense_argmax():
    v=torch.tensor([[3,3,-2],[1,4,5],[-float('inf')]*3],dtype=torch.float16)
    i=torch.tensor([[8,2,4],[7,4,3],[5,3,2]],dtype=torch.int32)
    assert compact_argmax(v,i).tolist()==[2,3,0]
    assert torch.equal(compact_argmax(v,i),verifier_logits(v,i,10).argmax(1))

def case(device='cpu'):
    w=torch.arange(1,18,device=device)
    d=torch.tensor([99,1,2,3,99,0,6,99,8,0,10,99,99,-1,99,15,0],device=device)
    o=torch.tensor([0,4,7,11,12,14,17],device=device,dtype=torch.int32)
    s,c=prefix_verify(w,d,o,3)
    assert c.tolist()==[4,1,2,1,1,2]
    assert s.tolist()==[[1,2,3,4],[5,-1,-1,-1],[8,9,-1,-1],[12,-1,-1,-1],[13,-1,-1,-1],[15,16,-1,-1]]
    return s,c

def test_prefix():case()

def test_random_prefix():
    rng=random.Random(42);w=[];d=[];o=[0];expected=[];counts=[]
    for _ in range(512):
        n=rng.randint(1,8);t=[rng.randrange(1,1000) for _ in range(n)]
        proposals=[99]+[v if rng.random()<.8 else -1 for v in t[:-1]]
        length=next((i+1 for i in range(n-1) if proposals[i+1]!=t[i]),n)
        expected.append(t[:length]+[-1]*(8-length));counts.append(length)
        w+=t;d+=proposals;o.append(len(w))
    s,c=prefix_verify(torch.tensor(w),torch.tensor(d),torch.tensor(o),7)
    assert s.tolist()==expected and c.tolist()==counts

def test_audit():
    s,c=case();r=torch.tensor([0,2,2,0,1,1]);a=NS(sampled_token_ids=s,num_sampled=c,num_rejected=r)
    b=NS(sampled_token_ids=s.masked_fill(s==-1,999),num_sampled=c.clone(),num_rejected=r.clone())
    audit_equal(a,b)
    b.sampled_token_ids[0,0]=0
    with pytest.raises(RuntimeError,match='emitted'):audit_equal(a,b)
    b.num_rejected[0]=1
    with pytest.raises(RuntimeError,match='counts'):audit_equal(a,b)

def test_guard_fail_closed():
    assert not eligible(NS(),NS(),{}, {},0)

def test_cli():
    a=parser().parse_args(['--model','m','--out','o','--compact-greedy','audit','--profile-head-stages'])
    assert a.compact_greedy=='audit' and a.profile_head_stages

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cuda_compact():
    case('cuda')
    torch.manual_seed(42)
    for m,k in [(1,128),(32,64),(256,512),(1024,128)]:
        v=torch.randint(-5,6,(m,k),device='cuda').half()
        i=torch.stack([torch.randperm(2048,device='cuda')[:k] for _ in range(m)]).int()
        assert torch.equal(compact_argmax(v,i),verifier_logits(v,i,2048).argmax(1))
