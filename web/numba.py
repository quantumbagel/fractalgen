"""Browser-only decorator compatibility. Hot loops are installed by backend.py."""

prange = range


def get_num_threads():
    return 1


def njit(**options):
    return lambda fn: fn
