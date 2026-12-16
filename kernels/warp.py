from .build import load_for_current_device


def extension(bits=2):
    if bits==3:
        return load_for_current_device('warp3', 'v1', (7, 0))
    return load_for_current_device('warp', 'v4', (7, 0))
