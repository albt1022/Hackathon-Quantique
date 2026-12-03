"""Lattice instances (fpylll) and exact SVP ground truth."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import gaussian_heuristic

try:
    from fpylll import IntegerMatrix, LLL, BKZ, GSO, FPLLL
    from fpylll.algorithms.bkz2 import BKZReduction
    HAVE_FPYLLL = True
except ImportError:  # pragma: no cover
    HAVE_FPYLLL = False


@dataclass
class LatticeInstance:
    d: int
    seed: int
    B: np.ndarray          # LLL-reduced basis, rows, int64
    Bstar: np.ndarray      # Gram-Schmidt vectors (float)
    mu: np.ndarray         # GS coefficients
    log_vol: float
    gh: float              # Gaussian heuristic (length)
    lambda1_sq: int | None # exact squared length of a shortest vector (None if not computed)


def qary_instance(d: int, seed: int = 0, bits: int = 10, exact_svp: bool = True) -> LatticeInstance:
    """Random q-ary lattice of dimension d with k = d/2 (the G6K/SVP-challenge style
    'qary' generator of fplll), LLL-reduced. Exact lambda_1 by enumeration (fpylll)."""
    if not HAVE_FPYLLL:
        raise RuntimeError("fpylll is required: pip install fpylll")
    FPLLL.set_random_seed(seed)
    A = IntegerMatrix.random(d, "qary", k=d // 2, bits=bits)
    LLL.reduction(A)
    B = np.array([[A[i, j] for j in range(d)] for i in range(d)], dtype=np.int64)
    lam = None
    if exact_svp:
        A2 = IntegerMatrix.from_matrix(B.tolist())
        if d > 30:
            BKZ.reduction(A2, BKZ.Param(block_size=min(20, d), max_loops=4))
        lam = exact_lambda1_sq(A2)
    Bf = B.astype(float)
    Bstar, mu = gram_schmidt(Bf)
    log_vol = float(np.sum(np.log(np.linalg.norm(Bstar, axis=1))))
    return LatticeInstance(d, seed, B, Bstar, mu, log_vol, gaussian_heuristic(log_vol, d), lam)


def exact_lambda1_sq(A) -> int:
    """Exact squared lambda_1 by full (unpruned) Schnorr-Euchner enumeration (fplll)."""
    from fpylll import Enumeration, EnumerationError
    M = GSO.Mat(A)
    M.update_gso()
    r00 = M.get_r(0, 0)
    try:
        sols = Enumeration(M).enumerate(0, A.nrows, r00 * 1.0001, 0)
        coeffs = [int(round(c)) for c in sols[0][1]]
        v = A.multiply_left(coeffs)
        return int(sum(int(x) ** 2 for x in v))
    except EnumerationError:
        return int(sum(int(x) ** 2 for x in A[0]))


def gram_schmidt(B: np.ndarray):
    n = B.shape[0]
    Bs = np.zeros_like(B, dtype=float)
    mu = np.zeros((n, n))
    for i in range(n):
        v = B[i].astype(float).copy()
        for j in range(i):
            mu[i, j] = B[i] @ Bs[j] / (Bs[j] @ Bs[j])
            v -= mu[i, j] * Bs[j]
        Bs[i] = v
        mu[i, i] = 1.0
    return Bs, mu


class Sampler:
    """Randomised Babai / Klein-like sampler: walks the GSO from the last vector down,
    rounding with a random +-1 perturbation in the last `free` coordinates. Produces
    lattice vectors of length ~ a few times GH, as in classical Gauss-sieve codes."""

    def __init__(self, inst: LatticeInstance, rng: np.random.Generator, free: int | None = None):
        self.inst, self.rng = inst, rng
        self.free = free if free is not None else max(4, inst.d // 3)
        self.bs2 = np.einsum("ij,ij->i", inst.Bstar, inst.Bstar)

    def __call__(self) -> np.ndarray:
        d = self.inst.d
        B = self.inst.B
        Bs = self.inst.Bstar
        v = np.zeros(d, dtype=np.int64)
        for i in range(d - 1, -1, -1):
            c = -(v @ Bs[i]) / self.bs2[i]
            r = int(np.rint(c))
            if i >= d - self.free:
                r += int(self.rng.integers(-1, 2))
            elif self.rng.random() < 0.5:
                # Klein-style randomised rounding
                r = int(math.floor(c)) + (1 if self.rng.random() < (c - math.floor(c)) else 0)
            if r:
                v = v + r * B[i]
        if not v.any():
            return self()
        return v
