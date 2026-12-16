import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from swifthead import SwiftHead
from swifthead.assets import norm_importance,load_norm_importance,save_asset,load_asset
from swifthead.quantization import scores,encode
from swifthead.benchmarks.run import parser

class TestNormImportance(unittest.TestCase):
    def test_norm_proxy(self):
        torch.testing.assert_close(norm_importance(torch.tensor([-1.,2.])),torch.tensor([.4,1.6]))
        self.assertTrue(bool((norm_importance(torch.tensor([0.,2.]))>0).all()))
        with self.assertRaises(ValueError): norm_importance(torch.zeros(2))

    def test_fit_and_rank(self):
        w=torch.randn(67,256,generator=torch.Generator().manual_seed(42)).half()
        imp=norm_importance(torch.linspace(.2,3,256))
        a=SwiftHead(w,1.25,iters=3);b=SwiftHead(w,1.25,iters=3,importance=torch.ones(256))
        for name,t in a.named_buffers():torch.testing.assert_close(t,getattr(b,name),rtol=0,atol=0)
        h=SwiftHead(w,1.25,iters=3,importance=imp)
        ranking=scores(w,'residual',3,importance=imp).argsort(descending=True,stable=True)
        torch.testing.assert_close(h.indices[-64:].long(),ranking[:64].sort().values)
        self.assertFalse(torch.equal(h.indices,a.indices))
        # Same on-device format and FP16 reference buffer.
        self.assertEqual(h.packed.shape,a.packed.shape)
        self.assertTrue(torch.equal(h.fp16,w))
        self.assertTrue(torch.isfinite(h.reference(w[:2])).all())

    def test_three_planes(self):
        w=torch.randn(33,128,generator=torch.Generator().manual_seed(12)).half()
        h=SwiftHead(w,3,iters=4)
        self.assertEqual(h.packed.numel()*8,h.np*h.k*3)
        code=h.packed[:h.n].reshape(h.n,3,h.k//8)
        z=sum(torch.stack([(code[:,i]>>s)&1 for s in range(8)],-1).reshape(h.n,h.k).int()*(1<<i) for i in range(3))
        self.assertEqual(set((2*z-7).unique().tolist()),set(range(-7,8,2)))
        reconstructed=(2*z-7).float()*h.scales[:h.n,:1].float()*h.beta.float()
        x=w[:2];torch.testing.assert_close(h.reference(x),(x.float()@reconstructed.T).half(),atol=.02,rtol=.002)

    def test_norm_checkpoint_and_asset(self):
        try:from safetensors.torch import save_file
        except ImportError:self.skipTest('safetensors unavailable')
        w=torch.randn(33,128,generator=torch.Generator().manual_seed(42)).half()
        gamma=torch.linspace(.2,2,128).half()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'config.json').write_text(json.dumps({'model_type':'qwen3'}))
            save_file({'model.norm.weight':gamma},str(p/'model.safetensors'))
            imp,sha=load_norm_importance(p,128,'cpu')
            torch.testing.assert_close(imp,norm_importance(gamma))
            self.assertEqual(sha,hashlib.sha256(gamma.numpy().tobytes()).hexdigest())
            meta=dict(n=33,k=128,vocab=33,sha256_fp16=hashlib.sha256(w.numpy().tobytes()).hexdigest())
            h=SwiftHead(w,3,iters=2,importance=imp)
            f=p/'asset.pt';save_asset(h,meta,f,'residual',None,2,importance_mode='rmsnorm',norm_sha=sha)
            z=load_asset(w,meta,f)
            torch.testing.assert_close(z.reference(w[:2]),h.reference(w[:2]),rtol=0,atol=0)
            self.assertEqual(torch.load(f,weights_only=True)['calibration']['norm_sha256'],sha)
        self.assertEqual(parser().parse_args(['--model','a/b','--out','x','--bits','3','--importance','rmsnorm']).importance,'rmsnorm')
