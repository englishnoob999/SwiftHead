import hashlib, io, contextlib, tempfile, unittest
from pathlib import Path
import torch
from swifthead import SwiftHead
from swifthead.assets import load_asset, save_asset
from swifthead.quantization import bit_partition, scores, SUPPORTED_BITS
from swifthead.benchmarks.run import parser as bench_parser
from swifthead.benchmarks.evaluate import parser as eval_parser

class MixedWidths(unittest.TestCase):
    def test_exact_partitions(self):
        for bits,ks,bs in [(1,(4096,),(1,)),(1.125,(3584,512),(1,2)),(1.25,(3072,1024),(1,2)),(1.5,(2048,2048),(1,2)),(2,(4096,),(2,)),(3,(4096,),(3,))]:
            self.assertEqual(bit_partition(4096,bits),(ks,bs))
        for k,bits in [(128,1.125),(64,1.25),(32,1.5),(256,4),(256,1.1)]:
            with self.assertRaises(ValueError): bit_partition(k,bits)
    def test_ranked_channels_and_mma_padding(self):
        w=torch.randn(65,256,generator=torch.Generator().manual_seed(42)).half()
        ranking=scores(w,'residual',2).argsort(descending=True,stable=True)
        for bits in (1.125,1.25,1.5):
            h=SwiftHead(w,bits,iters=2);n2=int(256*(bits-1))
            self.assertEqual(h.ks,(256-n2,n2))
            torch.testing.assert_close(h.indices[-n2:].long(),ranking[:n2].sort().values)
            self.assertEqual(h.packed_mma.shape,(h.np//8,sum((k+127)//128*b for k,b in zip(h.ks,h.bs)),32))
            off=0
            for k,b in zip(h.ks,h.bs):
                blocks=(k+127)//128;part=h.packed_mma[:,off:off+blocks*b].reshape(h.np//8,blocks,b,32);rem=k//16%8
                if rem:self.assertTrue(torch.all(((part[:,-1].long() & 0xffffffff) >> (4*rem)) == 0))
                off+=blocks*b
            for m in (1,2,4,8,16):
                x=w[:m].contiguous()
                for route,ref in [('pop_shared',h.reference(x,True)),('mma_fp16',h.tc_reference(x,'mma_fp16'))]:
                    torch.testing.assert_close(h.coarse(x,route=route),ref,rtol=0,atol=0)
        with self.assertRaises(ValueError): SwiftHead(w,1.125,fraction=.25)
        for bits in (4,):
            with self.assertRaises(ValueError): SwiftHead(w,bits)
    def test_asset_fraction_validation_and_legacy_pure(self):
        w=torch.randn(64,256,generator=torch.Generator().manual_seed(42)).half()
        meta=dict(n=64,k=256,vocab=64,sha256_fp16=hashlib.sha256(w.numpy().tobytes()).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            for bits in SUPPORTED_BITS:
                h=SwiftHead(w,bits,iters=2);p=Path(td)/f'{bits:g}.pt';save_asset(h,meta,p,'residual',None,2)
                a=torch.load(p,weights_only=True);self.assertEqual(a['calibration']['fraction'],bits-1)
                z=load_asset(w,meta,p)
                for name,t in h.named_buffers():torch.testing.assert_close(t,getattr(z,name),rtol=0,atol=0)
                a['calibration']['fraction']=.25 if bits in (1,2,3) else .75;torch.save(a,p)
                if bits in (1,2,3):self.assertEqual(load_asset(w,meta,p).weight_bits,bits)
                else:
                    with self.assertRaisesRegex(ValueError,'invalid mixed partition'):load_asset(w,meta,p)
    def test_cli(self):
        args=['--model','a/b','--out','results/test']
        for bits in SUPPORTED_BITS:self.assertEqual(bench_parser().parse_args(args+['--bits',str(bits)]).bits,bits)
        self.assertEqual(eval_parser().parse_args(args+['--bits','1','1.125','1.5']).bits,[1,1.125,1.5])
        self.assertEqual(eval_parser().parse_args(args).candidates,2048)
        for parser in (bench_parser(),eval_parser()):
            for bits in ('4',):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parser.parse_args(args+['--bits',bits])
if __name__=='__main__':unittest.main()
