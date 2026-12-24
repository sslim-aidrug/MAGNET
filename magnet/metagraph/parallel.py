"""Fork-based parallel helpers over molecule positions.

Workers are forked after fn is set, so fn may close over large in-memory data without pickling it.
parallel_map keeps position order and gives the same result as a sequential loop.
"""
import multiprocessing as mp
import os

DEFAULT_WORKERS = os.cpu_count() or 1
_FN = None


def _init():
    import torch
    torch.set_num_threads(1)


def _map(chunk):
    return [_FN(k) for k in chunk]


def _chunks(n, chunk):
    return [range(i, min(i + chunk, n)) for i in range(0, n, chunk)]


def parallel_map(fn, n, workers=DEFAULT_WORKERS, chunk=256):
    global _FN
    _FN = fn
    if workers <= 1 or n <= chunk:
        return [fn(k) for k in range(n)]
    with mp.get_context('fork').Pool(workers, initializer=_init) as pool:
        return [r for part in pool.imap(_map, _chunks(n, chunk)) for r in part]
