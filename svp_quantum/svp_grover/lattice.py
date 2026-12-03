"""Lattice instances for the SVP-as-unstructured-search experiment.

An SVP instance here is a BKZ-reduced integer basis B (rows = basis vectors)
plus everything both the classical and the quantum searcher need:

* lambda1^2 and the number M of non-zero vectors with ||v||^2 <= lambda1^2
  (exact, from fpylll enumeration);
* a *rigorous* coefficient box that contains every lattice vector of norm <= R:
  for v = x B we have x = v B^{-1}, so |x_i| = |<v, d_i>| <= R ||d_i|| where
  d_i is the i-th column of B^{-1} (the dual basis).  The box is
  prod_i [-c_i, c_i] with c_i = floor(R ||d_i||).

Unstructured search = scan (classically) or Grover-search (quantumly) this box
for a non-zero x with ||x B||^2 <= R^2.  The same box, threshold and success
criterion are used on both sides.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from fpylll import BKZ, GSO, LLL, Enumeration, IntegerMatrix
from fpylll import FPLLL


@dataclass
class SVPInstance:
    n: int
    seed: int
    q_bits: int
    bkz_beta: int
    basis: np.ndarray                  # n x n int64, rows are basis vectors
    lambda1_sq: int
    n_shortest: int                    # M: # non-zero v with ||v||^2 <= lambda1^2
    b1_sq: int                         # ||b_1||^2 (a priori upper bound on lambda1^2)
    gh: float                          # Gaussian heuristic radius
    box_lambda1: list = field(default_factory=list)   # c_i for R = lambda1
    box_b1: list = field(default_factory=list)        # c_i for R = ||b_1||
    shortest_coeffs: list = field(default_factory=list)
    lambda1_exact: bool = True

    # ---- derived sizes -------------------------------------------------
    @staticmethod
    def log2_box(c):
        return float(sum(math.log2(2 * ci + 1) for ci in c))

    @staticmethod
    def qubits_per_coord(c):
        # offset-binary encoding u_i = x_i + c_i in [0, 2c_i]  ->  ceil(log2(2c_i+1)) qubits
        return [math.ceil(math.log2(2 * ci + 1)) for ci in c]   # c_i = 0 -> 0 qubits (x_i fixed to 0)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("basis")
        d["log2_box_lambda1"] = self.log2_box(self.box_lambda1)
        d["log2_box_b1"] = self.log2_box(self.box_b1)
        d["search_qubits_lambda1"] = sum(self.qubits_per_coord(self.box_lambda1))
        d["search_qubits_b1"] = sum(self.qubits_per_coord(self.box_b1))
        d["max_abs_entry"] = int(np.abs(self.basis).max())
        return d


def _dual_column_norms(B: np.ndarray) -> np.ndarray:
    Binv = np.linalg.inv(B.astype(np.float64))
    return np.linalg.norm(Binv, axis=0)


def coefficient_box(B: np.ndarray, radius_sq: float) -> list[int]:
    """Rigorous box: |x_i| <= R * ||B^{-1}[:, i]|| (tiny slack for float error)."""
    norms = _dual_column_norms(B)
    R = math.sqrt(radius_sq)
    return [int(math.floor(R * nd * (1 + 1e-9) + 1e-9)) for nd in norms]


def gaussian_heuristic(B: np.ndarray) -> float:
    n = B.shape[0]
    logdet = np.linalg.slogdet(B.astype(np.float64))[1]
    return math.exp((math.lgamma(n / 2 + 1) + logdet) / n) / math.sqrt(math.pi)


def make_instance(n: int, seed: int = 0, q_bits: int = 10, bkz_beta: int | None = None,
                  count_cap: int = 10_000, exact_max_n: int = 50) -> SVPInstance:
    """Random q-ary lattice (k = n/2), BKZ-beta reduced.

    n <= exact_max_n: exact lambda1 and M by enumeration.
    n >  exact_max_n: Gaussian-heuristic lambda1 (lambda1^2 := ceil(GH^2)) and M = 2,
                      flagged by `lambda1_exact = False` (used only for extrapolation).
    """
    FPLLL.set_random_seed(seed)
    A = IntegerMatrix.random(n, "qary", k=n // 2, bits=q_bits)
    beta = min(n, 20) if bkz_beta is None else bkz_beta
    LLL.reduction(A)
    if beta >= 3:
        BKZ.reduction(A, BKZ.Param(block_size=beta, max_loops=8,
                                   flags=BKZ.MAX_LOOPS | BKZ.AUTO_ABORT))
    M_ = GSO.Mat(A)
    M_.update_gso()
    B = np.array([[A[i, j] for j in range(n)] for i in range(n)], dtype=np.int64)
    b1_sq = int(np.dot(B[0], B[0]))

    if n > exact_max_n:
        gh = gaussian_heuristic(B)
        lam_sq = min(b1_sq, int(math.ceil(gh * gh)))
        return SVPInstance(n=n, seed=seed, q_bits=q_bits, bkz_beta=beta, basis=B,
                           lambda1_sq=lam_sq, n_shortest=2, b1_sq=b1_sq, gh=gh,
                           box_lambda1=coefficient_box(B, lam_sq),
                           box_b1=coefficient_box(B, b1_sq), lambda1_exact=False)

    # exact lambda1 (Schnorr-Euchner enumeration, radius = ||b_1||^2)
    enum = Enumeration(M_, nr_solutions=1)
    sol = enum.enumerate(0, n, float(b1_sq), 0)
    x0 = np.rint(np.array(sol[0][1])).astype(np.int64)
    v0 = x0 @ B
    lam_sq = int(np.dot(v0, v0))

    # count all non-zero vectors with ||v||^2 <= lambda1^2 (fpylll returns one of +-v)
    enum = Enumeration(M_, nr_solutions=count_cap)
    sols = enum.enumerate(0, n, lam_sq * (1 + 1e-9) + 0.5, 0)
    shortest = []
    for _, coeffs in sols:
        x = np.rint(np.array(coeffs)).astype(np.int64)
        v = x @ B
        if 0 < int(np.dot(v, v)) <= lam_sq:
            shortest.append(x.tolist())
    n_short = 2 * len(shortest)

    inst = SVPInstance(
        n=n, seed=seed, q_bits=q_bits, bkz_beta=beta, basis=B,
        lambda1_sq=lam_sq, n_shortest=n_short, b1_sq=b1_sq,
        gh=gaussian_heuristic(B),
        box_lambda1=coefficient_box(B, lam_sq),
        box_b1=coefficient_box(B, b1_sq),
        shortest_coeffs=shortest,
    )
    # sanity: every shortest vector lies in the lambda1 box
    for x in shortest:
        assert all(abs(xi) <= ci for xi, ci in zip(x, inst.box_lambda1)), "box not rigorous?!"
    return inst


def toy_instance(B, seed: int = 0) -> SVPInstance:
    """Instance from a user-given small integer basis (for emulator demos)."""
    B = np.array(B, dtype=np.int64)
    n = B.shape[0]
    A = IntegerMatrix.from_matrix(B.tolist())
    M_ = GSO.Mat(A)
    M_.update_gso()
    b1_sq = int(min(np.dot(b, b) for b in B))
    enum = Enumeration(M_, nr_solutions=1)
    sol = enum.enumerate(0, n, float(b1_sq), 0)
    x0 = np.rint(np.array(sol[0][1])).astype(np.int64)
    lam_sq = int(np.dot(x0 @ B, x0 @ B))
    enum = Enumeration(M_, nr_solutions=1000)
    sols = enum.enumerate(0, n, lam_sq + 0.5, 0)
    shortest = [np.rint(np.array(c)).astype(np.int64).tolist() for _, c in sols]
    return SVPInstance(n=n, seed=seed, q_bits=0, bkz_beta=0, basis=B, lambda1_sq=lam_sq,
                       n_shortest=2 * len(shortest), b1_sq=int(np.dot(B[0], B[0])),
                       gh=gaussian_heuristic(B), box_lambda1=coefficient_box(B, lam_sq),
                       box_b1=coefficient_box(B, int(np.dot(B[0], B[0]))),
                       shortest_coeffs=shortest)
