"""Experimental Humming SM89 compact writer, with fail-closed source patching.
No installed Humming files or production SwiftHead routes are modified.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import re
import shutil

MARKER = 'SWIFTHEAD_COMPACT_EPILOGUE_V1'
GEOMETRIES = tuple((w,l) for w in (32,64) for l in (1,2,4))


def geometry(width, local):
    if (width,local) not in GEOMETRIES:
        raise ValueError('supported width=32/64, local=1/2/4')
    return width,local


def compact_columns(n,width,local):
    geometry(width,local)
    if n%width or n<=0: raise ValueError('vocab must be divisible by tile width')
    return n//width*local


def _replace_once(s,old,new,where):
    if s.count(old)!=1: raise RuntimeError(f'unsupported Humming source: {where}: expected exactly one {old!r}')
    return s.replace(old,new,1)

# Insert into the real SM8x legacy writer, after all Humming scaling / intra-CTA
# reductions. One four/eight-lane subgroup reads one 32/64-column tile.
# FP16 score ordering in high 16 bits, inverse local token offset in low 16.
# Keep the top L in descending key order; INT32 global topk can consume directly.
_WRITER = r'''
    // SWIFTHEAD_COMPACT_EPILOGUE_V1: no dense global stores.
    constexpr uint32_t sw_width = @WIDTH@;
    constexpr uint32_t sw_local = @LOCAL@;
    constexpr uint32_t sw_lanes = sw_width / 8;
    constexpr uint32_t sw_vocab = ProblemShape::N - PadShape::N;
    constexpr uint32_t sw_groups = sw_vocab / sw_width;
    static_assert(!kUseStreamK && !kUseTmaC && !kIsIndexedGemm && !kIsGroupedGemm,
                  "SwiftHead compact supports only complete dense non-TMA tiles");
    static_assert(sw_vocab % sw_width == 0 && kColumns % sw_width == 0,
                  "SwiftHead compact requires aligned vocabulary and N tiles");
    static_assert(kWriterThreads % 32 == 0, "SwiftHead requires whole writer warps");
    static_assert(std::is_same<ElementC, Float16>::value, "SwiftHead compact requires FP16 output");
    if (first_column % 64 != 0 || col_offset % sw_width != 0 || slice_count > 1) {
      asm volatile("trap;");
      return;
    }
    constexpr uint32_t sw_tasks = kRows * (kColumns / sw_width);
    constexpr uint32_t sw_workers = kWriterThreads / sw_lanes;
    const uint32_t sw_writer = ctx.math_thread_id() % kWriterThreads;
    const uint32_t sw_lane = sw_writer % sw_lanes;
    const unsigned sw_mask = ((1u << sw_lanes) - 1u) << ((sw_writer % 32) / sw_lanes * sw_lanes);
    const uint32_t sw_base = offsetof(SharedStorage, reduce) / 128 % 8;
    int32_t *sw_out = reinterpret_cast<int32_t *>(gmem_ptr_raw);
    // Same shared-memory address and swizzle as write_legacy's int4 read.
    for (uint32_t task = sw_writer / sw_lanes; task < sw_tasks; task += sw_workers) {
      uint32_t local_row = task % kRows;
      uint32_t local_col = task / kRows * sw_width;
      uint32_t global_col = col_offset + first_column + local_col;
      uint32_t block_row = first_row + local_row;
      if (local_row >= valid_rows || block_row >= block_output_shape_m || global_col >= sw_vocab) continue;
      uint32_t smem_row = ((first_column + local_col) / 64) * kStorageRows + local_row;
      uint32_t smem_col = local_col % 64 / 8 + sw_lane;
      uint32_t swizzled_col = smem_col ^ ((smem_row + sw_base) % 8);
      int4 val = ctx.smem.reduce[buffer_offset + smem_row * 8 + swizzled_col];
      uint32_t words[4] = {(uint32_t)val.x,(uint32_t)val.y,(uint32_t)val.z,(uint32_t)val.w};
      int32_t keys[8];
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < 8; ++j) {
        uint32_t bits = (words[j / 2] >> (16 * (j % 2))) & 0xffffu;
        if (bits == 0x8000u) bits = 0; // canonical signed zero
        uint32_t rank = (bits & 0x8000u) ? ((~bits) & 0xffffu) : (bits ^ 0x8000u);
        keys[j] = (int32_t)(((rank ^ 0x8000u) << 16) | (sw_width - 1 - (sw_lane * 8 + j)));
      }
      PRAGMA_UNROLL
      for (uint32_t k = 0; k < sw_local; ++k) {
        int32_t best = (int32_t)0x80000000u;
        PRAGMA_UNROLL
        for (uint32_t j = 0; j < 8; ++j) best = best > keys[j] ? best : keys[j];
        PRAGMA_UNROLL
        for (uint32_t delta = sw_lanes / 2; delta > 0; delta >>= 1) {
          int32_t other = __shfl_xor_sync(sw_mask, best, delta, sw_lanes);
          best = best > other ? best : other;
        }
        PRAGMA_UNROLL
        for (uint32_t j = 0; j < 8; ++j) if (keys[j] == best) keys[j] = (int32_t)0x80000000u;
        if (sw_lane == 0) {
          size_t index = ((size_t)(row_offset + block_row) * sw_groups + global_col / sw_width) * sw_local + k;
          sw_out[index] = best;
        }
      }
    }
    return;
'''


def patch_writer(src,width,local,*,compact_abi=True):
    geometry(width,local)
    if MARKER in src: raise RuntimeError('already patched writer')
    # Verify source structure, not only filename; unknown layouts must not run.
    required=('uint32_t kRows = kOutputRows','uint32_t kColumns = BlockShape::N',
              'uint32_t kStorageRows = kRows','uint32_t kWriterThreads = kNumMathThreads',
              'uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;',
              'uint32_t smem_row = (first_column / 64 + column_block) * kStorageRows + local_row;',
              'uint32_t swizzled_col = smem_col ^ ((smem_row + smem_base) % 8);',
              'uint32_t smem_offset = buffer_offset + smem_row * 8 + swizzled_col;',
              'int4 val = ctx.smem.reduce[smem_offset];',
              'gmem_ptr[gmem_offset] = val;', 'gmem_ptr_raw = reinterpret_cast<int4 *>')
    missing=[x for x in required if x not in src]
    if missing: raise RuntimeError('unsupported Humming writer layout; missing '+repr(missing))
    anchor='    constexpr uint32_t total_write_int4s = kRows * kColumns / 8;'
    body=_WRITER.replace('@WIDTH@',str(width)).replace('@LOCAL@',str(local))
    # Keep dense source below for provenance but compile away after return.
    src=_replace_once(src,anchor,body+'\n'+anchor,'write_legacy')
    if compact_abi:
        # seek() must not compute a pointer outside compact allocation.
        src=_replace_once(src,'gmem_ptr = gmem_ptr_raw + offset;','gmem_ptr = gmem_ptr_raw;','seek')
    return src


def patch_launcher(src,width,local):
    geometry(width,local)
    # Preserve standard dtype/device/alignment checks; change only output shape.
    # C remains an opaque FP16 tensor, reinterpreted as int32 keys in Python.
    old='expected_shape.push_back(kernel_data.problem_shape_n - kernel_data.pad_shape_n);'
    new=f'''ASSERT_CHECK(kernel_data.gemm_type_id == 0 && !kernel_data.use_tma_c, "SwiftHead requires dense non-TMA output");
  ASSERT_CHECK((kernel_data.problem_shape_n - kernel_data.pad_shape_n) % {width} == 0, "SwiftHead vocab alignment");
  expected_shape.push_back((kernel_data.problem_shape_n - kernel_data.pad_shape_n) / {width} * {2*local});'''
    src=_replace_once(src,old,new,'check_tensor_c')
    # Prevent implicit dense allocation; the benchmark always supplies outputs.
    old='if (c.has_value()) return c.value();'
    new=old+'\n  ASSERT_CHECK(false, "SwiftHead compact launcher requires explicit output buffer");'
    return _replace_once(src,old,new,'may_make_tensor_c')


def disable_precompiled_launcher(src):
    # The patched shape checker must actually be compiled, not loaded from wheel.
    anchor='def _get_precompiled_launcher_path()'
    if anchor not in src:
        raise RuntimeError('unsupported launcher loader; cannot guarantee fresh shape checker')
    match=re.search(r'^def _get_precompiled_launcher_path\(\)[^\n]*:\n',src,re.M)
    if not match: raise RuntimeError('unknown precompiled launcher signature')
    return src[:match.end()]+'    return None  # SwiftHead isolated experimental launcher\n'+src[match.end():]


def digest_bytes(b):return hashlib.sha256(b).hexdigest()


def find_source():
    spec=importlib.util.find_spec('humming')
    if spec is None or spec.origin is None:raise RuntimeError('Humming not installed')
    return Path(spec.origin).resolve().parent


def prepare_copy(source,root,width,local,*,compact_abi=True):
    """Copy package then patch; prevalidate all modifications before writing."""
    source=Path(source).resolve();root=Path(root).resolve()
    if root.exists():raise FileExistsError(root)
    if source in root.parents or root in source.parents:raise ValueError('copy location overlaps original package')
    rel=Path('include/humming/epilogue/gmem_writer.cuh')
    writer=(source/rel).read_text()
    changes={rel:patch_writer(writer,width,local,compact_abi=compact_abi)}
    if compact_abi:
        rel2=Path('csrc/launcher/tensor.h'); rel3=Path('ops/utils.py')
        changes[rel2]=patch_launcher((source/rel2).read_text(),width,local)
        changes[rel3]=disable_precompiled_launcher((source/rel3).read_text())
    root.mkdir(parents=True)
    try:
        dest=root/'humming';shutil.copytree(source,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for path,s in changes.items():(dest/path).write_text(s)
        manifest=dict(marker=MARKER,source=str(source),package=str(dest),width=width,local=local,compact_abi=compact_abi,
                      source_hashes={str(p):digest_bytes((source/p).read_bytes()) for p in changes},
                      patched_hashes={str(p):digest_bytes((dest/p).read_bytes()) for p in changes})
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        return manifest
    except BaseException:
        shutil.rmtree(root);raise


def pack_dense_keys(y,width,local):
    """CPU/GPU reference for finite FP16 [M,N]; identical local tie ordering."""
    import torch
    if y.dtype!=torch.float16 or y.ndim!=2:raise ValueError('FP16 logits required')
    n=y.shape[1];compact_columns(n,width,local)
    b=y.contiguous().view(torch.int16).to(torch.int32)&65535
    b=torch.where(b==32768,0,b)
    rank=torch.where((b&32768)!=0,(~b)&65535,b^32768)
    key=((rank^32768)<<16).view(len(y),n//width,width)
    key=key | (width-1-torch.arange(width,dtype=torch.int32,device=y.device))
    return key.topk(local,dim=-1,sorted=True).values.reshape(len(y),-1).contiguous()


def merge_keys(keys,n,width,local,k):
    """Global K from compact INT32 keys; ties across groups need not match dense."""
    import torch
    if keys.dtype!=torch.int32 or keys.ndim!=2 or keys.shape[1]!=compact_columns(n,width,local) or not 0<k<=keys.shape[1]:
        raise ValueError('bad compact key geometry')
    val,idx=keys.topk(k,dim=-1,sorted=False)
    return ((idx//local)*width+width-1-(val&65535)).to(torch.int32).contiguous()


def key_digest(keys):
    return digest_bytes(keys.detach().contiguous().cpu().numpy().tobytes())


def dense_key_digest(y,width,local,chunk=16):
    h=hashlib.sha256()
    for lo in range(0,len(y),chunk):
        h.update(pack_dense_keys(y[lo:lo+chunk],width,local).cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    """Read-only compatibility probe, no CUDA imports or compilation."""
    import argparse
    from importlib.metadata import version,PackageNotFoundError
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dense-abi',action='store_true')
    a=p.parse_args()
    src=find_source();print('Humming package:',src)
    try:print('Version:',version('humming-kernels'))
    except PackageNotFoundError:print('Version: unknown')
    writer=src/'include/humming/epilogue/gmem_writer.cuh'
    print('writer SHA256:',digest_bytes(writer.read_bytes()))
    patch_writer(writer.read_text(),32,2,compact_abi=not a.dense_abi)
    if not a.dense_abi:
        patch_launcher((src/'csrc/launcher/tensor.h').read_text(),32,2)
        disable_precompiled_launcher((src/'ops/utils.py').read_text())
    print('Source anchors match; no files changed. CUDA compilation and numerical audit still required.')

if __name__=='__main__':main()
