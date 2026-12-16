import tempfile
from pathlib import Path
import unittest
import torch
from swifthead.humming_epilogue import (pack_dense_keys, merge_keys, dense_key_digest,
    key_digest, compact_columns, patch_writer, patch_launcher, disable_precompiled_launcher, prepare_copy, MARKER)

# Structural fixture: exact audited anchors, not pretending to be a CUDA compilation.
WRITER='''template <uint32_t kRows = kOutputRows, uint32_t kColumns = BlockShape::N, uint32_t kStorageRows = kRows, uint32_t kWriterThreads = kNumMathThreads>
void write_legacy() {
    constexpr uint32_t total_write_int4s = kRows * kColumns / 8;
    uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;
    uint32_t smem_row = (first_column / 64 + column_block) * kStorageRows + local_row;
    uint32_t swizzled_col = smem_col ^ ((smem_row + smem_base) % 8);
    uint32_t smem_offset = buffer_offset + smem_row * 8 + swizzled_col;
    int4 val = ctx.smem.reduce[smem_offset];
    gmem_ptr[gmem_offset] = val;
}
gmem_ptr_raw = reinterpret_cast<int4 *>(ptr);
gmem_ptr = gmem_ptr_raw + offset;
'''
LAUNCHER='''if (c.has_value()) return c.value();
expected_shape.push_back(kernel_data.problem_shape_n - kernel_data.pad_shape_n);
'''
LOADER='''def _get_precompiled_launcher_path() -> Path | None:
    return original()
'''

class TestHummingEpilogue(unittest.TestCase):
    def test_local_and_merge(self):
        for width in (32,64):
            for local in (1,2,4):
                with self.subTest(width=width,local=local):
                    g=torch.Generator().manual_seed(2)
                    y=torch.randn(7,width*8,generator=g).half()
                    y[:,0]=0.;y[:,1]=-0.;y[:,width-1]=10.;y[:,width-2]=10.
                    keys=pack_dense_keys(y,width,local)
                    ids=(torch.arange(8)[None,:,None]*width+width-1-(keys.view(7,8,local)&65535)).long()
                    # stable descending values breaks equal scores by lower local ID
                    expected=y.reshape(7,8,width).argsort(dim=-1,descending=True,stable=True)[:,:,:local]+torch.arange(8)[None,:,None]*width
                    self.assertTrue(torch.equal(ids,expected))
                    merged=merge_keys(keys,width*8,width,local,min(7,keys.shape[1])).long()
                    chosen=y.gather(1,merged).sort(dim=-1,descending=True).values
                    ref=y.gather(1,ids.reshape(7,-1)).topk(7,dim=-1).values
                    self.assertTrue(torch.equal(chosen,ref))
                    self.assertEqual(dense_key_digest(y,width,local,chunk=2),key_digest(keys))
    def test_negative_and_zero_order(self):
        y=torch.full((1,32),-65504.,dtype=torch.float16)
        y[0,3]=-0.;y[0,4]=0.;y[0,5]=-.25;y[0,7]=.25
        keys=pack_dense_keys(y,32,4)
        self.assertEqual((31-(keys&65535)).tolist(),[[7,3,4,5]])
    def test_patch_guard(self):
        p=patch_writer(WRITER,32,2)
        self.assertIn(MARKER,p);self.assertIn('sw_width = 32',p);self.assertIn('sw_local = 2',p)
        self.assertIn('!kUseStreamK',p);self.assertNotIn('gmem_ptr_raw + offset',p)
        self.assertIn('gmem_ptr_raw + offset',patch_writer(WRITER,32,2,compact_abi=False))
        for src in ('unknown',p,WRITER.replace('int4 val =','int4 abc =')):
            with self.assertRaises(RuntimeError):patch_writer(src,32,2)
        with self.assertRaises(ValueError):compact_columns(33,32,2)
    def test_launcher(self):
        p=patch_launcher(LAUNCHER,64,4)
        self.assertIn('/ 64 * 8',p);self.assertIn('requires explicit output',p)
        self.assertIn('return None',disable_precompiled_launcher(LOADER))
        with self.assertRaises(RuntimeError):disable_precompiled_launcher('unknown')
    def test_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'stock'/'humming';dst=Path(tmp)/'exp'
            for name,data in [('include/humming/epilogue/gmem_writer.cuh',WRITER),('csrc/launcher/tensor.h',LAUNCHER),('ops/utils.py',LOADER)]:
                p=src/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data)
            info=prepare_copy(src,dst,32,2)
            self.assertTrue(info['compact_abi']);self.assertEqual(len(info['patched_hashes']),3)
            self.assertEqual((src/'include/humming/epilogue/gmem_writer.cuh').read_text(),WRITER)
            self.assertIn(MARKER,(dst/'humming/include/humming/epilogue/gmem_writer.cuh').read_text())
            with self.assertRaises(FileExistsError):prepare_copy(src,dst,32,2)
            with self.assertRaises(ValueError):prepare_copy(src,src/'nested',32,2)

if __name__=='__main__':unittest.main()
