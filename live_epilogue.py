"""Coexistence of standard and compact Humming kernels in one isolated package.
Each cubin carries its own output geometry; launcher validates real allocation.
No runtime branching in the GEMM writer, no global mutation of installed Humming.
"""
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import tempfile
from .humming_epilogue import (GEOMETRIES, _WRITER, _replace_once, patch_writer,
    disable_precompiled_launcher, find_source, compact_columns, merge_keys, pack_dense_keys)

VERSION='live-epi-v2'
WRITER='include/humming/epilogue/gmem_writer.cuh'
KERNEL='kernel/humming.py'
UTILS='csrc/launcher/utils.h'
ELF='csrc/launcher/elf.h'
LAUNCHER='csrc/launcher/launcher.cpp'
TENSOR='csrc/launcher/tensor.h'
LOADER='ops/utils.py'
FILES=(WRITER,KERNEL,UTILS,ELF,LAUNCHER,TENSOR,LOADER)


def patched_sources(source):
    src={p:(Path(source)/p).read_text() for p in FILES}
    # Reuse the exact writer that passed the isolated GPU audit. Compile-time
    # geometry macros are absent for all ordinary vLLM/Humming cubins.
    patch_writer(src[WRITER],32,2)
    body=_WRITER.replace('@WIDTH@','SWIFTHEAD_WIDTH').replace('@LOCAL@','SWIFTHEAD_LOCAL')
    anchor='    constexpr uint32_t total_write_int4s = kRows * kColumns / 8;'
    src[WRITER]=_replace_once(src[WRITER],anchor,'#ifdef SWIFTHEAD_WIDTH\n'+body+'\n#else\n'+anchor,WRITER)
    # Close the conditional before the next function, preserving original body.
    anchor='  template <uint32_t kColumns = BlockShape::N>\n  CUDA_INLINE void write_chunk'
    end='  }\n\n'+anchor
    src[WRITER]=_replace_once(src[WRITER],end,'#endif\n  }\n\n'+anchor,WRITER)
    anchor='gmem_ptr = gmem_ptr_raw + offset;'
    src[WRITER]=_replace_once(src[WRITER],anchor,'\n#ifdef SWIFTHEAD_WIDTH\n      gmem_ptr = gmem_ptr_raw;\n#else\n      '+anchor+'\n#endif',WRITER)
    # A subclass supplies a class attribute before dataclass initialization.
    # The generated CUDA source and cubin cache key differ by geometry.
    anchor='        self.code = CODE_TEMPLATE.render(**template_args)'
    src[KERNEL]=_replace_once(src[KERNEL],anchor,anchor+'''\n        _sw_geom = getattr(self, '_swifthead_geometry', None)
        if _sw_geom is not None:
            _w, _l = _sw_geom
            self.code = (f"#define SWIFTHEAD_WIDTH {_w}\\n#define SWIFTHEAD_LOCAL {_l}\\n"
                         + self.code + f'\\nextern "C" __constant__ uint32_t SWIFTHEAD_COMPACT_GEOMETRY = {(_w << 16) | _l};\\n')''',KERNEL)
    src[UTILS]=_replace_once(src[UTILS],'  bool use_block_scaled_mma;\n};','  bool use_block_scaled_mma;\n  uint32_t swifthead_geometry = 0;\n};',UTILS)
    anchor='  uint32_t getUint32(const std::string &name) {'
    src[ELF]=_replace_once(src[ELF],anchor,'  bool hasSymbol(const std::string &name) const { return symbolOffsets.count(name) != 0; }\n\n'+anchor,ELF)
    anchor='      reader.getBool("USE_BLOCK_SCALED_MMA")};'
    src[LAUNCHER]=_replace_once(src[LAUNCHER],anchor,anchor+'''\n  if (reader.hasSymbol("SWIFTHEAD_COMPACT_GEOMETRY")) {
    metadata.swifthead_geometry = reader.getUint32("SWIFTHEAD_COMPACT_GEOMETRY");
    uint32_t w = metadata.swifthead_geometry >> 16, l = metadata.swifthead_geometry & 65535;
    ASSERT_CHECK((w == 32 || w == 64) && (l == 1 || l == 2 || l == 4), "invalid SwiftHead geometry");
    ASSERT_CHECK(metadata.gemm_type_id == 0 && !metadata.use_stream_k && !metadata.use_tma_c,
                 "invalid SwiftHead compact kernel metadata");
  }''',LAUNCHER)
    anchor='  expected_shape.push_back(kernel_data.problem_shape_n - kernel_data.pad_shape_n);'
    src[TENSOR]=_replace_once(src[TENSOR],anchor,'''  uint32_t n = kernel_data.problem_shape_n - kernel_data.pad_shape_n;
  if (kernel_data.swifthead_geometry) {
    uint32_t w = kernel_data.swifthead_geometry >> 16, l = kernel_data.swifthead_geometry & 65535;
    ASSERT_CHECK(n % w == 0, "SwiftHead output alignment");
    n = n / w * 2 * l;
  }
  expected_shape.push_back(n);''',TENSOR)
    anchor='  if (c.has_value()) return c.value();'
    src[TENSOR]=_replace_once(src[TENSOR],anchor,anchor+'\n  ASSERT_CHECK(!kernel_data.swifthead_geometry, "SwiftHead compact requires explicit output");',TENSOR)
    src[LOADER]=disable_precompiled_launcher(src[LOADER])
    return src


def prepare_live_copy(root=None, source=None):
    """Prepare the isolated source before importing Humming."""
    from filelock import FileLock
    source=Path(source or find_source()).resolve()
    changes=patched_sources(source)
    # Include all package files in identity: JIT source and Python changes matter.
    digest=hashlib.sha256(VERSION.encode())
    for p in sorted(source.rglob('*')):
        if p.is_file() and p.suffix in ('.py','.h','.hpp','.cuh','.cpp','.cu'):
            digest.update(str(p.relative_to(source)).encode());digest.update(p.read_bytes())
    for name,code in sorted(changes.items()):digest.update(name.encode());digest.update(code.encode())
    key=digest.hexdigest()
    root=Path(root or os.getenv('SWIFTHEAD_EPILOGUE_CACHE',str(Path.home()/'.cache/swifthead/live_epilogue'))).resolve()
    root.mkdir(parents=True,exist_ok=True);dest=root/key
    if source in dest.parents or dest in source.parents:raise ValueError('overlapping Humming source and copy')
    with FileLock(str(root/(key+'.lock'))):
        if not dest.exists():
            tmp=Path(tempfile.mkdtemp(prefix='build-',dir=root))
            try:
                shutil.copytree(source,tmp/'humming',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
                for name,code in changes.items():(tmp/'humming'/name).write_text(code)
                (tmp/'manifest.json').write_text(json.dumps(dict(version=VERSION,key=key,source=str(source),patched={n:hashlib.sha256(c.encode()).hexdigest() for n,c in changes.items()})))
                tmp.rename(dest)
            finally:
                if tmp.exists():shutil.rmtree(tmp)
        manifest=json.loads((dest/'manifest.json').read_text())
        if manifest['key']!=key:raise RuntimeError('isolated Humming identity mismatch')
        for name,code in changes.items():
            if (dest/'humming'/name).read_text()!=code:raise RuntimeError('isolated Humming source changed: '+name)
    return dest,key


def worker_env(env=None):
    env=dict(os.environ if env is None else env)
    dest,key=prepare_live_copy()
    env['PYTHONPATH']=str(dest)+os.pathsep+env.get('PYTHONPATH','')
    env['HUMMING_CACHE_DIR']=str(dest/'jit-cache')
    env['HUMMING_DISABLE_PARALLEL_BUILD']='1'
    env['SWIFTHEAD_EPILOGUE_ROOT']=str(dest)
    env['SWIFTHEAD_EPILOGUE_ID']=key
    return env


@lru_cache(maxsize=None)
def compact_kernel_class(base,width,local):
    """Humming KernelRuntime caches by cls.__name__, device and kwargs.
    Include geometry in the *class name*, not just a class attribute.
    A class named CompactKernel for every geometry aliases cubins even
    when our own (M, width, local) dictionary keys differ.
    """
    if (width,local) not in GEOMETRIES:raise ValueError('bad geometry')
    return type(f'SwiftHeadCompactW{width}L{local}',(base,),
                {'_swifthead_geometry':(width,local),'__module__':__name__})


def check_compact_kernel(kernel,width,local):
    # Verify actual generated source, not a class attribute: an upstream
    # instance-cache hit could have returned an object with stale code.
    prefix=f'#define SWIFTHEAD_WIDTH {width}\n#define SWIFTHEAD_LOCAL {local}\n'
    marker=f'SWIFTHEAD_COMPACT_GEOMETRY = {(width << 16) | local};'
    if not getattr(kernel,'code','').startswith(prefix) or marker not in kernel.code:
        raise RuntimeError(f'Humming compact JIT geometry mismatch W={width} L={local}; refusing launch')


class CompactProjection:
    def __init__(self,projection,n):
        import humming
        import torch
        root=os.environ.get('SWIFTHEAD_EPILOGUE_ROOT')
        if not root or Path(humming.__file__).resolve().parent!=Path(root).resolve()/'humming':
            raise RuntimeError('Compact requires isolated Humming prepared by the SwiftHead vLLM plugin or benchmark launcher')
        if len(projection.parts)!=1 or projection.encoding!='wide' or projection.activation!='fp8':
            raise ValueError('compact needs single complete wide FP8 projection')
        self.projection=projection;self.layer=projection.parts[0][0];self.n=n;self.configs={};self.qualified=set()
        if torch.cuda.get_device_capability(self.layer.weight.device)!=(8,9):raise ValueError('compact epilogue qualified on SM89 only')

    def prepare(self,m,width,local):
        import torch
        from humming.kernel.humming import HummingKernel
        from .benchmarks.profile_humming_epilogue import _config
        key=(m,width,local)
        if key in self.configs:return self.configs[key]
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('compact JIT during capture')
        if (width,local) not in GEOMETRIES:raise ValueError('bad geometry')
        tuning=_config(self.layer,m,self.layer.weight.device)
        if tuning['block_shape'][1]%width:raise ValueError('incompatible N tile')
        layer,compute,tune=HummingKernel._resolve_configs(self.layer.humming_config.to_str(),{'gemm_type':'dense'},tuning,self.layer.weight.device)
        opts=layer|compute|tune;num_sms=opts.pop('num_sms',0)
        kernel=compact_kernel_class(HummingKernel,width,local)(**opts)
        check_compact_kernel(kernel,width,local)
        for (_,w,l),(_,_,previous) in self.configs.items():
            if (w,l)!=(width,local) and previous.kernel_id==kernel.kernel_id:
                raise RuntimeError('different compact geometries share a kernel ID; refusing launch')
        configs=torch.tensor([0,1<<30,kernel.kernel_id,num_sms],dtype=torch.int64,device='cpu')
        self.configs[key]=(configs,tuning,kernel)
        return self.configs[key]

    def keys(self,x,width,local):
        import torch
        from humming.ops.launcher import launch_kernel
        cfg,_,_=self.configs[(len(x),width,local)]
        q,s=self.projection.convert(x)[0];layer=self.layer
        out=torch.empty((len(x),2*compact_columns(self.n,width,local)),dtype=torch.float16,device=x.device)
        launch_kernel(configs=cfg,inputs=q,weight=layer.weight,weight_scale=layer.weight_scale,
                      weight_scale_2=getattr(layer,'weight_scale_2',None),input_scale=s,
                      zero_point=getattr(layer,'zero_point',None),bias=getattr(layer,'bias',None),
                      outputs=out,locks=layer.locks,top_k=1)
        return out.view(torch.int32)

    def audit(self,x,width,local):
        import torch
        key=(len(x),width,local)
        if key in self.qualified:return
        _,tuning,_=self.prepare(*key)
        for z in (x,(-x).contiguous()):
            q,s=self.projection.convert(z)[0]
            dense=self.layer(q,input_scale=s,tuning_config=tuning)
            got=self.keys(z,width,local)
            for i in range(0,len(z),16):
                y=dense[i:i+16]
                if not bool(torch.isfinite(y).all()) or not torch.equal(pack_dense_keys(y,width,local),got[i:i+16]):
                    raise RuntimeError(f'compact writer audit failed M={len(x)} W={width} L={local}')
            # Do not hold the preceding dense reference across the next GEMM.
            del y,dense,got,q,s
        self.qualified.add(key)

    def ids(self,x,width,local,k):
        return merge_keys(self.keys(x,width,local),self.n,width,local,k)
