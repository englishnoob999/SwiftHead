from .build import load_for_current_device


def extension(bits=2):
    # mma.sync.aligned.m16n8k16 requires Ampere (SM 80) or later.
    if bits==3:
        return load_for_current_device('mma3', 'v1', (8, 0), ('-Xptxas=-v',))
    return load_for_current_device('mma', 'v2', (8, 0), ('-Xptxas=-v',))
