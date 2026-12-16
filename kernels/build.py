"""Build SwiftHead JIT extensions for the active GPU, not the image's arch list."""
from functools import lru_cache
from pathlib import Path
import os


def architecture_flags(capability, minimum=(7, 0)):
    major, minor = capability
    if (major, minor) < minimum:
        raise RuntimeError(
            f'SwiftHead CUDA kernel requires SM {minimum[0]}.{minimum[1]} or newer; '
            f'active GPU is SM {major}.{minor}'
        )
    arch = f'{major}{minor}'
    # PyTorch cpp_extension suppresses its auto-generated architecture flags
    # when extra_cuda_cflags contains an explicit arch flag. Do not mutate
    # TORCH_CUDA_ARCH_LIST: other libraries may legitimately use that setting.
    return arch, f'-gencode=arch=compute_{arch},code=sm_{arch}'


def load_for_current_device(kernel, version, minimum, extra_flags=()):
    import torch
    arch, flag = architecture_flags(torch.cuda.get_device_capability(), minimum)
    return _load(kernel, version, arch, flag, tuple(extra_flags))


@lru_cache(None)
def _load(kernel, version, arch, flag, extra_flags):
    from torch.utils.cpp_extension import load
    return load(
        name=f'swifthead_{kernel}_{version}_sm{arch}',
        sources=[str(Path(__file__).with_name(f'{kernel}.cu'))],
        extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', flag, *extra_flags],
        verbose=bool(int(os.getenv('SWIFTHEAD_VERBOSE', '0'))),
    )
