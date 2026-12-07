"""Persistence-diagram computation with an on-disk cache (giotto-ph = parallel Ripser)."""
import hashlib
import time

import numpy as np
from gph import ripser_parallel

from config import RESULTS

CACHE = RESULTS / "diagrams"
CACHE.mkdir(parents=True, exist_ok=True)


def _key(d):
    return hashlib.sha1(np.ascontiguousarray(d, dtype=np.float64).tobytes()).hexdigest()[:16]


def diagrams(d, name=None, verbose=True):
    """[H0, H1] Vietoris-Rips diagrams of a (scaled) distance matrix, cached by content hash."""
    f = CACHE / f"{name + '_' if name else ''}{_key(d)}.npz"
    if f.exists():
        z = np.load(f)
        return [z["h0"], z["h1"]]
    t = time.time()
    dg = ripser_parallel(d, metric="precomputed", maxdim=1, n_threads=-1)["dgms"]
    np.savez_compressed(f, h0=dg[0], h1=dg[1])
    if verbose:
        print(f"    PH {name or ''}: {time.time() - t:.1f}s, H1 bars={len(dg[1])}", flush=True)
    return [dg[0], dg[1]]
