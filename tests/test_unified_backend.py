import json
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from swifthead.benchmarks.unified_backend import RouteCache, UnifiedRoutes, geometry_options
from swifthead.benchmarks.hybrid_backend import HybridBackend
from swifthead.live_epilogue import patched_sources, prepare_live_copy, WRITER,KERNEL,UTILS,ELF,LAUNCHER,TENSOR,LOADER
from swifthead.benchmarks.evaluate import parser


def test_cache(tmp_path,monkeypatch):
    monkeypatch.setenv('SWIFTHEAD_ROUTE_CACHE',str(tmp_path))
    monkeypatch.setenv('SWIFTHEAD_ROUTE_CACHE_MODE','on')
    c=RouteCache({'role':'target','greedy_output':False})
    r={'selected':{'backend':'compact','width':64,'local':2},'selected_us':10}
    c.write(64,r)
    assert c.read(64)==r and c.read(32) is None
    assert RouteCache({'role':'draft','greedy_output':False}).read(64) is None
    assert RouteCache({'role':'target','greedy_output':True}).read(64) is None
    (c.root/'m64.json').write_text('[]')
    assert c.read(64) is None
    monkeypatch.setenv('SWIFTHEAD_ROUTE_CACHE_MODE','refresh')
    assert RouteCache(c.identity).read(64) is None


def test_native_output_and_options(monkeypatch):
    h=NS(fp16=torch.tensor([[1.,0.],[0.,1.]],dtype=torch.float16),n=2)
    b=HybridBackend(h,2,'individual','warp4','packed')
    x=torch.tensor([[2.,1.],[0.,1.]],dtype=torch.float16)
    v,i=b.project(x,{'backend':'native'})
    assert v.tolist()==[[2.],[1.]] and i.tolist()==[[0],[1]]
    u=UnifiedRoutes.__new__(UnifiedRoutes);u.b=b;u.compact=None;u.native_allowed=False
    assert [c['backend'] for c in u.options(2,{'route':'auto','refiner':'warp4'})]==['packed']
    u.native_allowed=True
    assert [c['backend'] for c in u.options(2,{'route':'auto','refiner':'warp4'})]==['packed','native']
    monkeypatch.setenv('SWIFTHEAD_EPILOGUE_GEOMETRIES','64x2,32x2,64x2')
    assert geometry_options()==[(64,2),(32,2)]
    monkeypatch.setenv('SWIFTHEAD_EPILOGUE_GEOMETRIES','128x1')
    with pytest.raises(ValueError):geometry_options()


def test_source_isolation(tmp_path):
    from test_humming_epilogue import WRITER as original, LAUNCHER as tensor, LOADER as loader
    writer=original.replace('\n}\ngmem_ptr_raw','\n  }\n\n  template <uint32_t kColumns = BlockShape::N>\n  CUDA_INLINE void write_chunk() {}\ngmem_ptr_raw')
    originals={WRITER:writer,KERNEL:'        self.code = CODE_TEMPLATE.render(**template_args)\n',
        UTILS:'  bool use_block_scaled_mma;\n};',ELF:'  uint32_t getUint32(const std::string &name) {',
        LAUNCHER:'      reader.getBool("USE_BLOCK_SCALED_MMA")};',TENSOR:tensor.replace('expected_shape.push_back','  expected_shape.push_back').replace('if (c.has_value())','  if (c.has_value())'),LOADER:loader}
    source=tmp_path/'original'/'humming'
    for name,data in originals.items():
        f=source/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(data)
    p=patched_sources(source)
    assert '#ifdef SWIFTHEAD_WIDTH' in p[WRITER] and 'gmem_ptr_raw + offset' in p[WRITER]
    assert 'SWIFTHEAD_COMPACT_GEOMETRY' in p[KERNEL] and 'SWIFTHEAD_COMPACT_GEOMETRY' in p[LAUNCHER]
    assert 'swifthead_geometry' in p[TENSOR] and 'requires explicit output' in p[TENSOR]
    dest,key=prepare_live_copy(tmp_path/'cache',source)
    assert prepare_live_copy(tmp_path/'cache',source)==(dest,key)
    assert all((source/n).read_text()==v for n,v in originals.items())
    (dest/'humming'/WRITER).write_text('broken')
    with pytest.raises(RuntimeError):prepare_live_copy(tmp_path/'cache',source)


def test_cli():
    a=parser().parse_args(['--model','x','--out','y','--target-coarse-backend','unified','--draft-coarse-backend','compact'])
    assert a.target_coarse_backend=='unified' and a.draft_coarse_backend=='compact'


def test_geometry_distinct_in_upstream_name_keyed_cache():
    from swifthead.live_epilogue import compact_kernel_class,check_compact_kernel
    # Mirrors Humming KernelRuntime.__new__: same class NAME + kwargs hits.
    class FakeKernel:
        instances={}
        def __new__(cls,**kw):
            key=(cls.__name__,tuple(sorted(kw.items())))
            if key not in cls.instances:
                obj=object.__new__(cls);w,l=cls._swifthead_geometry
                obj.code=(f'#define SWIFTHEAD_WIDTH {w}\n#define SWIFTHEAD_LOCAL {l}\n'
                          f'SWIFTHEAD_COMPACT_GEOMETRY = {(w<<16)|l};')
                obj.kernel_id=len(cls.instances)+1
                cls.instances[key]=obj
            return cls.instances[key]
    ids=set()
    for w in (32,64):
        for l in (1,2,4):
            k=compact_kernel_class(FakeKernel,w,l)(shape_n=32000)
            check_compact_kernel(k,w,l);ids.add(k.kernel_id)
            assert compact_kernel_class(FakeKernel,w,l)(shape_n=32000) is k
    assert len(ids)==6
    k=compact_kernel_class(FakeKernel,32,2)(shape_n=32000)
    with pytest.raises(RuntimeError,match='geometry mismatch'):check_compact_kernel(k,64,2)


def test_role_geometry_options(monkeypatch):
    monkeypatch.delenv('SWIFTHEAD_EPILOGUE_GEOMETRIES',raising=False)
    monkeypatch.delenv('SWIFTHEAD_TARGET_EPILOGUE_GEOMETRIES',raising=False)
    monkeypatch.delenv('SWIFTHEAD_DRAFT_EPILOGUE_GEOMETRIES',raising=False)
    assert set(geometry_options('target'))=={(w,l) for w in (32,64) for l in (1,2,4)}
    monkeypatch.setenv('SWIFTHEAD_DRAFT_EPILOGUE_GEOMETRIES','none')
    monkeypatch.setenv('SWIFTHEAD_TARGET_EPILOGUE_GEOMETRIES','32x1,64x2')
    assert geometry_options('draft')==[]
    assert geometry_options('target')==[(32,1),(64,2)]
    assert len(geometry_options())==6
