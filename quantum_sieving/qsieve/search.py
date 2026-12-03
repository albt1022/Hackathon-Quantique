"""Search backends evaluated on *identical* instances.

An instance is the data of one pair-reduction search inside the sieve:
  N       : size of the search space (the list, or a bucket)
  marked  : boolean mask, marked[i] = f(i) = "v_i reduces the query vector"
  passes  : optional boolean mask, passes[i] = g(i) = "popcount filter accepts v_i"

Every backend returns (index or None, cost record). The quantum backends are *exact
classical simulations of the measurement statistics* of Grover / amplitude
amplification: after j iterations with M marked items out of N the measurement yields
a uniformly random marked item with probability sin^2((2j+1)θ), sin^2 θ = M/N
[BBHT98, Lemma 1]. This is exact (not an approximation) for Grover with a uniform
initial state and a phase oracle, so no statevector is needed; see
`statevector_grover` for a brute-force cross-check used in the tests.

Cost units (kept separate so they can be priced later by the Qualtran module):
  classical : 'ip' (full inner-product predicate f), 'pc' (popcount filter g)
  quantum   : 'G'  (Grover iterations of the f-oracle), 'Gg' (iterations of the g-oracle),
              'Rfg' (reflections about f∩g, AGPS20 Alg. 2), 'ip' (classical verification
              of measured candidates).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Instance:
    marked: np.ndarray                    # bool[N]
    passes: Optional[np.ndarray] = None   # bool[N] (popcount filter), optional

    @property
    def N(self) -> int:
        return int(self.marked.size)

    @property
    def M(self) -> int:
        return int(self.marked.sum())


@dataclass
class Cost:
    ip: float = 0.0       # classical inner products (incl. verification of quantum outputs)
    pc: float = 0.0       # classical popcounts
    G: float = 0.0        # Grover iterations with the exact predicate as oracle
    Gg: float = 0.0       # Grover iterations with the popcount oracle
    Rfg: float = 0.0      # reflections about f∩g (inner-product oracle calls inside Alg. 2)
    measurements: int = 0
    found: bool = False
    false_negative: bool = False   # instance had a (detectable) solution but search reported none

    def __iadd__(self, o: "Cost"):
        for k in ("ip", "pc", "G", "Gg", "Rfg", "measurements"):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        return self


def _pick(mask: np.ndarray, rng) -> int:
    idx = np.flatnonzero(mask)
    return int(idx[rng.integers(idx.size)])


# --------------------------------------------------------------------------------------
# Classical
# --------------------------------------------------------------------------------------

def classical_scan(inst: Instance, rng) -> tuple[Optional[int], Cost]:
    """Linear scan in uniformly random order, stop at first marked element."""
    N, M = inst.N, inst.M
    c = Cost()
    if M == 0:
        c.ip = N
        return None, c
    # position of the first marked element in a random permutation (exact sampling)
    perm_pos = rng.permutation(N)
    first = int(perm_pos[inst.marked].min())
    c.ip = first + 1
    c.found = True
    return _pick(inst.marked, rng), c


def classical_scan_expected(N: int, M: int) -> float:
    """E[# queries] of random-order scan: (N+1)/(M+1) if M>0 else N."""
    return N if M == 0 else (N + 1) / (M + 1)


def classical_filtered(inst: Instance, rng) -> tuple[Optional[int], Cost]:
    """G6K-style: popcount every candidate, inner product only on popcount hits."""
    assert inst.passes is not None
    N = inst.N
    c = Cost()
    order = rng.permutation(N)
    good = inst.marked[order] & inst.passes[order]
    hits = np.flatnonzero(good)
    stop = int(hits[0]) + 1 if hits.size else N
    c.pc = stop
    c.ip = int(inst.passes[order][:stop].sum())
    if hits.size:
        c.found = True
        return int(order[hits[0]]), c
    c.false_negative = inst.M > 0
    return None, c


# --------------------------------------------------------------------------------------
# Quantum (exact measurement statistics)
# --------------------------------------------------------------------------------------

def grover_success_prob(N: int, M: int, j: int) -> float:
    if M == 0:
        return 0.0
    th = math.asin(math.sqrt(M / N))
    return math.sin((2 * j + 1) * th) ** 2


def grover_known_M(inst: Instance, rng, max_rounds: int = 64) -> tuple[Optional[int], Cost]:
    """Idealised Grover with M known: j* = floor(pi/(4θ)), repeat on failure.
    M = 0: one full run of floor(pi/4 sqrt N) iterations then report 'none'
    (the convention used in 'repeat until a search fails' analyses)."""
    N, M = inst.N, inst.M
    c = Cost()
    if M == 0:
        c.G = math.floor(math.pi / 4 * math.sqrt(N))
        c.ip = 1
        c.measurements = 1
        return None, c
    th = math.asin(math.sqrt(M / N))
    j = max(0, math.floor(math.pi / (4 * th)))
    p = grover_success_prob(N, M, j)
    for _ in range(max_rounds):
        c.G += j
        c.ip += 1
        c.measurements += 1
        if rng.random() < p:
            c.found = True
            return _pick(inst.marked, rng), c
    c.false_negative = True
    return None, c


def grover_bbht(inst: Instance, rng, lam: float = 6 / 5, budget_factor: float = 4.5
                ) -> tuple[Optional[int], Cost]:
    """BBHT98 Theorem 3 (unknown number of solutions), with an iteration budget of
    budget_factor * sqrt(N) after which the search reports 'none'. Expected cost
    <= 4.5 sqrt(N/M) when M >= 1 [BBHT98]; with M = 0 it always spends the budget.
    False negatives (M>0 but budget exhausted) are recorded."""
    N, M = inst.N, inst.M
    c = Cost()
    budget = budget_factor * math.sqrt(N)
    m = 1.0
    th = math.asin(math.sqrt(M / N)) if M else 0.0
    while c.G + c.measurements <= budget:
        j = int(rng.integers(0, max(1, int(m))))
        c.G += j
        c.ip += 1                     # classical check of the measured candidate
        c.measurements += 1
        if M and rng.random() < math.sin((2 * j + 1) * th) ** 2:
            c.found = True
            return _pick(inst.marked, rng), c
        m = min(lam * m, math.sqrt(N))
    c.false_negative = M > 0
    return None, c


def grover_filtered(inst: Instance, rng, max_rounds: int = 200) -> tuple[Optional[int], Cost]:
    """AGPS20 Algorithm 2 (FilteredQuantumSearch) with Proposition 1 parameters
    (gamma = 1, P = |g|, Q = 1, x = 1/5), simulated exactly:
       inner: j ~ U[0, m1) Grover iterations on the popcount oracle g
              -> root of g w.p. p = sin^2((2j+1)θ_g)
       outer: k ~ U[0, m2) amplitude-amplification rounds on f∩g
              -> root of f∩g w.p. sin^2((2k+1)θ_h), sin^2 θ_h = p |f∩g| / |g|
    Cost: 2kj + j + ... G(g) applications ((2k+1) A_j calls, each j iterations) and k R_{f∩g}.
    Repeated until success or until a run with |f∩g| = 0 is detected as failure."""
    assert inst.passes is not None
    N = inst.N
    G_ = int(inst.passes.sum())
    FG = int((inst.passes & inst.marked).sum())
    c = Cost()
    if G_ == 0:
        c.Gg = math.floor(math.pi / 4 * math.sqrt(N))
        c.ip = 1
        c.false_negative = inst.M > 0
        return None, c
    P, Q, x = G_, 1, 0.2
    m1 = max(1, math.ceil(math.pi / 4 * math.sqrt(N / P)))
    m2 = max(1, math.ceil(math.sqrt(P / (3 * x * Q))))
    thg = math.asin(math.sqrt(min(1.0, G_ / N)))
    for _ in range(max_rounds):
        j = int(rng.integers(0, m1))
        k = int(rng.integers(0, m2))
        c.Gg += (2 * k + 1) * j
        c.Rfg += k
        c.ip += 1
        c.measurements += 1
        if FG:
            p = math.sin((2 * j + 1) * thg) ** 2
            thh = math.asin(math.sqrt(min(1.0, p * FG / G_)))
            if rng.random() < math.sin((2 * k + 1) * thh) ** 2:
                c.found = True
                return _pick(inst.passes & inst.marked, rng), c
        else:
            # one complete (failed) run certifies "no detectable solution"
            return None, c
    c.false_negative = True
    return None, c


BACKENDS = {
    "classical": classical_scan,
    "classical_popcount": classical_filtered,
    "grover_knownM": grover_known_M,
    "grover_bbht": grover_bbht,
    "grover_popcount": grover_filtered,
}


def find_all(backend, inst: Instance, rng) -> tuple[list[int], Cost]:
    """Find all marked items by repeated search, removing each found item, until a
    search fails (AGPS20 §6.1 convention). The classical scan instead does one full
    pass (it sees every element anyway)."""
    total = Cost()
    if backend in (classical_scan,):
        total.ip = inst.N
        found = list(np.flatnonzero(inst.marked))
        total.found = bool(found)
        return found, total
    if backend in (classical_filtered,):
        total.pc = inst.N
        total.ip = int(inst.passes.sum())
        found = list(np.flatnonzero(inst.marked & inst.passes))
        total.found = bool(found)
        return found, total
    marked = inst.marked.copy()
    passes = None if inst.passes is None else inst.passes.copy()
    alive = np.ones(inst.N, dtype=bool)
    found: list[int] = []
    while True:
        sub = np.flatnonzero(alive)
        sinst = Instance(marked[sub], None if passes is None else passes[sub])
        i, c = backend(sinst, rng)
        total += c
        if i is None:
            total.false_negative = c.false_negative
            break
        gi = int(sub[i])
        found.append(gi)
        alive[gi] = False
    total.found = bool(found)
    return found, total


# --------------------------------------------------------------------------------------
# Brute-force statevector cross-check (small N only)
# --------------------------------------------------------------------------------------

def statevector_grover(marked: np.ndarray, j: int) -> float:
    """Apply j Grover iterations to |+>^{log N} (N = len(marked), power of two) with
    phase oracle on `marked`; return the probability of measuring a marked index."""
    N = marked.size
    psi = np.full(N, 1 / math.sqrt(N))
    sign = np.where(marked, -1.0, 1.0)
    for _ in range(j):
        psi = psi * sign                    # oracle
        psi = 2 * psi.mean() - psi          # diffusion 2|s><s| - I
    return float((psi[marked] ** 2).sum())
