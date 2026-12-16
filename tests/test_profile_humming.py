import torch
import pytest
from swifthead.benchmarks.profile_humming import encode_odd, unpack_codes

@pytest.mark.parametrize('bits',[1,2,3])
@pytest.mark.parametrize('encoding',['affine','wide'])
def test_codebook(bits,encoding):
    q=torch.arange(-(2**bits-1),2**bits,2,dtype=torch.int16)
    c,b,mul=encode_odd(q,bits,encoding)
    assert int(c.min())>=0 and int(c.max())<2**b
    result=(c-2**(b-1))*mul+int(encoding=='affine')
    assert torch.equal(result,q.int())

def test_affine_projection():
    q=torch.tensor([[-3,-1,1,3],[3,-3,-1,1]],dtype=torch.int16)
    x=torch.tensor([[1.0,2.0,3.0,4.0],[-1.0,0.0,1.0,2.0]])
    alpha=torch.tensor([.5,.25])
    c,b,mul=encode_odd(q,2,'affine')
    actual=(x@(c-2**(b-1)).float().T)*(alpha*mul)+x.sum(1,keepdim=True)*alpha
    assert torch.equal(actual,(x@q.float().T)*alpha)

def test_planes():
    p=torch.tensor([[0b10101010,0b11001100]],dtype=torch.uint8)
    assert unpack_codes(p,2,8).tolist()==[[-3,-1,1,3,-3,-1,1,3]]
