"""Classical baseline with G6K (Albrecht, Ducas, Herold, Kirshanova, Postlethwaite,
Stevens, EUROCRYPT 2019) on the *same* lattice instances as the simulator.

We run G6K's plain sieves in full dimension (no dimensions-for-free, no pump) so the
success metric is identical to our simulator: the database contains a vector of squared
norm lambda_1^2. G6K's operation counters (xorpopcnt_total, fullscprods_total, ...)
are only populated when G6K is compiled with statistics enabled; the pip build is not,
so we record wall time and database size and take operation counts from our sieve.
"""
from __future__ import annotations

import time

try:
    from fpylll import IntegerMatrix
    from g6k import Siever, SieverParams
    HAVE_G6K = True
except ImportError:  # pragma: no cover
    HAVE_G6K = False

from .lattice import LatticeInstance


def run_g6k(inst: LatticeInstance, alg: str = "gauss", threads: int = 1, seed: int = 0) -> dict:
    if not HAVE_G6K:
        raise RuntimeError("G6K not installed (pip install g6k; needs libgmp-dev, cython, fpylll)")
    A = IntegerMatrix.from_matrix(inst.B.tolist())
    g = Siever(A, SieverParams(threads=threads, default_sieve=alg, seed=seed))
    g.initialize_local(0, 0, inst.d)
    t = time.time()
    g(alg=alg)
    wall = time.time() - t
    lifts = g.best_lifts()
    best = min((x[1] for x in lifts), default=float("inf"))
    # also look at the db itself: shortest vector in the sieving context
    r00 = g.M.get_r(0, 0)
    best = min(best, r00)
    target = inst.lambda1_sq
    return dict(d=inst.d, seed=inst.seed, alg=alg, wall_time=wall, db_size=len(g),
                best_sq=float(best), lambda1_sq=target,
                success=bool(target is not None and best <= target * (1 + 1e-9)))
