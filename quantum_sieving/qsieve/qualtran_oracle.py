"""Qualtran bloqs for one Grover iteration of the sieve's pair-reduction search.

The search: given a fixed (classical) query vector u and a list L = (v_0..v_{N-1})
stored in quantum-readable classical memory, find i such that v_i reduces u.

Two oracles are modelled:
  * PopcountOracle  -- the XOR-popcount (SimHash) filter used by G6K and costed in
                       Albrecht–Gheorghiu–Postlethwaite–Schanck (ePrint 2019/1161, "AGPS20").
                       |i>|-> -> (-1)^{[wt(h(u) xor h(v_i)) <= k]} |i>|->
  * InnerProductOracle -- the exact reduction test 2|<u,v_i>| > |v_i|^2 with b-bit
                       fixed-point coordinates (call-graph level model).

Three models for the data-loading step |i>|0> -> |i>|h(v_i)>:
  'qram'  : unit-cost QRAM (the "QRAM model" of Laarhoven / Chailloux–Loyer / EKdW):
            zero Toffolis, O(log N) depth. Physically: an active bucket-brigade
            device of N routers that we do NOT cost.
  'qrom'  : Babbush et al. unary-iteration QROM: ~N Toffolis, minimal ancillas.
  'qroam' : Berry et al. / Low-Kliuchnikov-Schaeffer select-swap QROAM (clean),
            ~N/λ + λ·b Toffolis with λ·b ancilla qubits (λ optimised by Qualtran).
"""
from __future__ import annotations

import math
from functools import cached_property
from typing import Dict

import attrs
from qualtran import Side, Bloq, BloqBuilder, QBit, QUInt, BQUInt, QAny, Register, Signature, Soquet
from qualtran.bloqs.arithmetic import HammingWeightCompute, LessThanConstant, XorK, Add
from qualtran.bloqs.basic_gates import Hadamard, XGate
from qualtran.bloqs.data_loading import QROAMClean, QROM
from qualtran.bloqs.mcmt import MultiControlZ
from qualtran.resource_counting import (
    get_cost_value, QECGatesCost, QubitCount, GateCounts, BloqCountDictT, SympySymbolAllocator,
)

LOOKUP_MODELS = ("qram", "qrom", "qroam")


def _clog2(N: int) -> int:
    return max(1, math.ceil(math.log2(N)))


@attrs.frozen
class UnitCostQRAM(Bloq):
    """|i>|0> -> |i>|x_i>, assumed free (QRAM model). Logical cost zero by fiat."""
    N: int
    bitsize: int
    is_adjoint: bool = False

    @cached_property
    def signature(self) -> Signature:
        return Signature([
            Register("selection", BQUInt(_clog2(self.N), self.N)),
            Register("target0_", QAny(self.bitsize), side=Side.LEFT if self.is_adjoint else Side.RIGHT),
        ])

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QECGatesCost):
            return GateCounts()
        if isinstance(cost_key, QubitCount):
            return _clog2(self.N) + self.bitsize
        return NotImplemented

    def adjoint(self):
        return attrs.evolve(self, is_adjoint=not self.is_adjoint)

    def __str__(self):
        return f"QRAM[N={self.N}]"


def _lookup(model: str, N: int, b: int):
    if model == "qram":
        return UnitCostQRAM(N, b)
    if model == "qrom":
        return QROM.build_from_bitsize((N,), (b,))
    if model == "qroam":
        return QROAMClean.build_from_bitsize((N,), (b,))
    raise ValueError(model)


@attrs.frozen
class PopcountOracle(Bloq):
    """Phase oracle for the popcount filter, fully decomposed (Figure 1 of AGPS20,
    re-implemented with Qualtran primitives: Gidney's HammingWeightCompute uses
    n - wt(n) ANDs and *measurement-based* uncomputation, i.e. 0 Toffolis to undo).
    """
    N: int            # list size (search space)
    n: int            # SimHash length (bits)
    k: int            # accept iff wt(h(u) xor h(v)) <= k
    hu: int = 0       # the fixed sketch h(u) (only Cliffords depend on it)
    model: str = "qroam"

    @cached_property
    def signature(self) -> Signature:
        return Signature([Register("idx", BQUInt(_clog2(self.N), self.N)), Register("phase", QBit())])

    def build_composite_bloq(self, bb: BloqBuilder, idx: Soquet, phase: Soquet) -> Dict[str, Soquet]:
        look = _lookup(self.model, self.N, self.n)
        thru = self.model == "qrom"   # QROM xors into an existing register
        if thru:
            out = bb.add_d(look, selection=idx, target0_=bb.allocate(self.n))
        else:
            out = bb.add_d(look, selection=idx)
        idx, t = out["selection"], out["target0_"]
        junk = out.get("junk_target0_", None)
        t = bb.add(XorK(QUInt(self.n), self.hu), x=t)
        t, hwj, wt = bb.add(HammingWeightCompute(self.n), x=t)
        wbits = wt.reg.dtype.bitsize if hasattr(wt, "reg") else _clog2(self.n + 1)
        wt, phase = bb.add(LessThanConstant(wbits, self.k + 1), x=wt, target=phase)
        t = bb.add(HammingWeightCompute(self.n).adjoint(), x=t, junk=hwj, out=wt)
        t = bb.add(XorK(QUInt(self.n), self.hu), x=t)
        kw = dict(selection=idx, target0_=t)
        if junk is not None:
            kw["junk_target0_"] = junk
        res = bb.add_d(look.adjoint(), **kw)
        idx = res["selection"]
        if thru:
            bb.free(res["target0_"])
        return {"idx": idx, "phase": phase}

    def __str__(self):
        return f"Popcount[N={self.N},n={self.n},k={self.k},{self.model}]"


@attrs.frozen
class Diffusion(Bloq):
    """D R_0 D^{-1} on m = ceil(log2 N) index qubits (N assumed a power of two, as AGPS20)."""
    N: int

    @cached_property
    def signature(self) -> Signature:
        return Signature([Register("idx", BQUInt(_clog2(self.N), self.N))])

    def build_composite_bloq(self, bb: BloqBuilder, idx: Soquet) -> Dict[str, Soquet]:
        m = _clog2(self.N)
        bits = bb.split(idx)
        bits = [bb.add(Hadamard(), q=q) for q in bits]
        if m == 1:
            bits[0] = bb.add(XGate(), q=bits[0])
            from qualtran.bloqs.basic_gates import ZGate
            bits[0] = bb.add(ZGate(), q=bits[0])
            bits[0] = bb.add(XGate(), q=bits[0])
        else:
            tgt = bb.add(XGate(), q=bits[-1])
            ctrls, tgt = bb.add(MultiControlZ(cvs=(0,) * (m - 1)), controls=bits[:-1], target=tgt)
            tgt = bb.add(XGate(), q=tgt)
            bits = list(ctrls) + [tgt]
        bits = [bb.add(Hadamard(), q=q) for q in bits]
        return {"idx": bb.join(bits, dtype=BQUInt(m, self.N))}


@attrs.frozen
class GroverIteration(Bloq):
    """G(g) = (D R_0 D^-1) R_g for the popcount oracle."""
    N: int
    n: int
    k: int
    model: str = "qroam"

    @cached_property
    def signature(self) -> Signature:
        return Signature([Register("idx", BQUInt(_clog2(self.N), self.N)), Register("phase", QBit())])

    def build_composite_bloq(self, bb, idx, phase):
        idx, phase = bb.add(PopcountOracle(self.N, self.n, self.k, 0, self.model), idx=idx, phase=phase)
        idx = bb.add(Diffusion(self.N), idx=idx)
        return {"idx": idx, "phase": phase}


@attrs.frozen
class InnerProductOracle(Bloq):
    """Exact test 2|<u,v_i>| > |v_i|^2 (call-graph model, not decomposed to gates).

    u is classical, v_i is loaded as d coordinates of b bits (+ |v_i|^2 precomputed).
    <u, v_i> = sum_j u_j v_ij: multiplication by a classical b_u-bit constant is a
    shift-and-add, ~b_u/2 additions of an acc-bit accumulator per coordinate.
    The comparison and absolute value add O(acc) Toffolis. Compute + uncompute.
    """
    N: int
    d: int
    b: int = 16          # bits per coordinate of v_i (G6K stores floats; 16 suffices to decide reduction w.h.p.)
    b_u: int = 16
    model: str = "qroam"

    @cached_property
    def acc(self) -> int:
        return self.b + self.b_u + _clog2(self.d) + 1

    @cached_property
    def signature(self) -> Signature:
        return Signature([Register("idx", BQUInt(_clog2(self.N), self.N)), Register("phase", QBit())])

    def build_call_graph(self, ssa: SympySymbolAllocator) -> BloqCountDictT:
        look = _lookup(self.model, self.N, self.d * self.b + self.acc)
        n_add = self.d * max(1, self.b_u // 2)
        return {
            look: 1,
            look.adjoint(): 1,
            Add(QUInt(self.acc)): 2 * n_add + 4,        # products (compute+uncompute) + |.|, compare
        }

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QubitCount):
            # index + loaded data + accumulator + comparator scratch + lookup ancillas
            look = _lookup(self.model, self.N, self.d * self.b + self.acc)
            return get_cost_value(look, QubitCount()) + 3 * self.acc + 2
        return NotImplemented


# --------------------------------------------------------------------------------------
# Convenience summaries
# --------------------------------------------------------------------------------------

def gate_summary(bloq: Bloq) -> dict:
    gc: GateCounts = get_cost_value(bloq, QECGatesCost())
    # Toffoli-equivalents: AND (=1 Toffoli, uncompute free), Toffoli/CSwap (1), 4 T = 1 Toffoli
    toffoli_eq = gc.and_bloq + gc.toffoli + gc.cswap + gc.t / 4.0
    return dict(
        toffoli_eq=toffoli_eq,
        and_bloq=gc.and_bloq, toffoli=gc.toffoli, cswap=gc.cswap, t=gc.t,
        clifford=gc.clifford, measurement=gc.measurement, rotation=gc.rotation,
        qubits=int(get_cost_value(bloq, QubitCount())),
        gate_counts=gc,
    )


def grover_iteration_summary(N: int, n: int, k: int | None = None, model: str = "qroam") -> dict:
    k = int(n / 3) if k is None else k
    s = gate_summary(GroverIteration(N, n, k, model))
    s.update(N=N, n=n, k=k, model=model)
    # logical reaction depth (Toffoli-depth) estimate per iteration:
    #  lookup: qram ~ log N ; qrom ~ N ; qroam ~ N/λ + log λ (select part sequential)
    m = _clog2(N)
    if model == "qram":
        look_depth = m
    elif model == "qrom":
        look_depth = N
    else:
        lam = 2 ** QROAMClean.build_from_bitsize((N,), (n,)).log_block_sizes[0]
        look_depth = math.ceil(N / lam) + math.ceil(math.log2(lam)) + 1
    # Hamming-weight adder tree depth ~ sum_{i<log n} (adder depth i) ~ log^2 n /2 ; comparator ~ log n ; MCZ ~ log m
    hw_depth = sum(range(1, _clog2(n) + 1))
    s["toffoli_depth"] = 2 * look_depth + 2 * hw_depth + _clog2(n) + _clog2(m) + 1
    return s


if __name__ == "__main__":
    for model in LOOKUP_MODELS:
        for N in (2 ** 10, 2 ** 20):
            s = grover_iteration_summary(N, 255, 85, model)
            print(model, N, {k: s[k] for k in ("toffoli_eq", "qubits", "toffoli_depth")})


# --------------------------------------------------------------------------------------
# Fast costing for cryptographic sizes
# --------------------------------------------------------------------------------------
# Decomposing the composite GroverIteration is exact but slow for log2 N > ~30 (the
# multi-controlled reflection is expanded qubit by qubit). Its cost is
#     core(n, k, m) + lookup(N, n) + lookup^dagger(N, n)
# where core (XOR, HammingWeight, comparator, uncompute, diffusion) depends on N only
# through m = ceil(log2 N), *linearly*. We fit the linear law from two exact
# decompositions with the unit-cost QRAM (zero-cost lookup) and add the lookup cost
# from Qualtran's QROM/QROAMClean bloqs directly. tests/test_qualtran.py checks this
# against the full decomposition for m <= 20.

from functools import lru_cache as _lru


@_lru(maxsize=None)
def _core_fit(n: int, k: int):
    m1, m2 = 8, 16
    s1 = gate_summary(GroverIteration(2 ** m1, n, k, "qram"))
    s2 = gate_summary(GroverIteration(2 ** m2, n, k, "qram"))
    slope_t = (s2["toffoli_eq"] - s1["toffoli_eq"]) / (m2 - m1)
    slope_q = (s2["qubits"] - s1["qubits"]) / (m2 - m1)
    return (s1["toffoli_eq"] - slope_t * m1, slope_t, s1["qubits"] - slope_q * m1, slope_q)


def _toff(gc: GateCounts) -> float:
    return gc.and_bloq + gc.toffoli + gc.cswap + gc.t / 4.0


@_lru(maxsize=None)
def lookup_cost(N: int, b: int, model: str, log_block_size: int | None = None) -> dict:
    if model == "qram":
        return dict(toffoli=0.0, ancilla=0, depth=_clog2(N), lam=1)
    if model == "qrom":
        bl = QROM.build_from_bitsize((N,), (b,))
        t = _toff(get_cost_value(bl, QECGatesCost())) * 2      # compute + uncompute (QROM is self-inverse)
        q = int(get_cost_value(bl, QubitCount()))
        return dict(toffoli=t, ancilla=max(0, q - _clog2(N) - b), depth=2 * N, lam=1)
    if model == "qroam":
        kw = {} if log_block_size is None else dict(log_block_sizes=(log_block_size,))
        bl = QROAMClean.build_from_bitsize((N,), (b,), **kw)
        t = _toff(get_cost_value(bl, QECGatesCost())) + _toff(get_cost_value(bl.adjoint(), QECGatesCost()))
        q = int(get_cost_value(bl, QubitCount()))
        lam = 2 ** bl.log_block_sizes[0]
        return dict(toffoli=t, ancilla=q - _clog2(N) - b, depth=2 * (math.ceil(N / lam) + bl.log_block_sizes[0]) + 2, lam=lam)
    raise ValueError(model)


def iteration_cost(N: int, n: int, k: int | None = None, model: str = "qroam",
                   log_block_size: int | None = None) -> dict:
    """Toffoli count, logical qubits and Toffoli depth of one Grover iteration G(g)."""
    k = int(n / 3) if k is None else k
    m = _clog2(N)
    a_t, b_t, a_q, b_q = _core_fit(n, k)
    lk = lookup_cost(N, n, model, log_block_size)
    core_t = a_t + b_t * m
    hw_depth = sum(range(1, _clog2(n) + 1))
    return dict(
        N=N, n=n, k=k, model=model,
        toffoli=core_t + lk["toffoli"],
        core_toffoli=core_t, lookup_toffoli=lk["toffoli"],
        qubits=int(round(a_q + b_q * m)) + lk["ancilla"],
        toffoli_depth=lk["depth"] + 2 * hw_depth + _clog2(n) + _clog2(m) + 1,
        lam=lk["lam"],
    )
