"""Qualtran resource estimate of the quantum-walk 2-sieve (Chailloux-Loyer 2021), compared
with Grover-in-bucket sieving (Laarhoven) and the classical BDGL sieve.

Sorbonne QI, Quantum Defense Hackathon 2026.

Model (CL21, Thm 1 / Thm 4 parameters, rho -> 0):
  list           N  = 2^(0.2075 d)
  bucket (QRACM) r  = N^c,  c  = 0.3696  -> 2^(0.0767 d)  sketches, classical data
  vertex         S  = N^c1, c1 = 0.2384  -> 2^(0.0495 d)  sketches held in quantum memory
  one FindAllSolutions = setup (S lookups + S^2/2 popcounts) + ~S walk steps (1/sqrt(eps delta) = S)
  #FindAllSolutions = N^(1-zeta), zeta = 0.1313; classical bucketing = N^(1+c-zeta) RAM ops.
One walk step (MNRS update on the Johnson graph J(r, S) + check), built from Qualtran bloqs:
  coin       : uniform choice of (slot to remove, index to insert); 'index not already in
               the vertex' is answered by the vertex data structure (log S QRAQM probes).
  remove x_j : delete from the vertex data structure (a radix tree keyed by sub-filter, as
               CL21's second filter layer requires): log S QRAQM accesses; U popcount tests
               against the vectors sharing x_j's sub-filter; counter -= .
  insert y   : QRACM lookup of the new sketch (QRAM / QROAM / QROM), insert into the data
               structure (log S QRAQM accesses), U popcount tests, counter += .
  check      : counter > 0 (comparator).
  U = N^rho tests per update; CL21 Thm 4 takes rho -> 0, we use U = 2 (optimistic).
QRAQM (quantum data, read + write) is priced either as unit cost ('qraqm=unit') or as a
swap network of S*b controlled swaps per access ('qraqm=circuit', Jaques-Schrottenloher).
Exponents only, o(d) terms dropped: read the absolute numbers as orders of magnitude and the
comparison between rows as the result.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from functools import cached_property

import attrs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "quantum_sieving"))

from qualtran import Bloq, QUInt, Signature                                    # noqa: E402
from qualtran.bloqs.arithmetic import Add, Equals, HammingWeightCompute, LessThanConstant  # noqa: E402
from qualtran.bloqs.basic_gates import CSwap                                    # noqa: E402
from qualtran.resource_counting import QECGatesCost, get_cost_value             # noqa: E402

from qsieve.qualtran_oracle import iteration_cost, lookup_cost                  # noqa: E402

B_BITS = 255          # SimHash sketch length, same as our Grover costing
K_THR = 85            # popcount threshold
U_TESTS = 2           # popcount tests per update (CL21: N^rho, rho -> 0)


def clog2(x: float) -> int:
    return max(1, math.ceil(math.log2(max(2.0, x))))


def toff(gc) -> float:
    return gc.and_bloq + gc.toffoli + gc.cswap + gc.t / 4.0


@attrs.frozen
class PopcountTest(Bloq):
    """wt(h(x) xor h(y)) <= k on two quantum b-bit registers (XOR = Cliffords)."""
    b: int = B_BITS
    k: int = K_THR

    @cached_property
    def signature(self) -> Signature:
        return Signature.build(x=self.b, y=self.b)

    def build_call_graph(self, ssa):
        w = clog2(self.b + 1)
        return {HammingWeightCompute(self.b): 1, LessThanConstant(w, self.k + 1): 1}


@attrs.frozen
class QRAQMAccess(Bloq):
    """Read or write one of S quantum b-bit slots, addressed in superposition."""
    S: int
    b: int = B_BITS
    model: str = "circuit"

    @cached_property
    def signature(self) -> Signature:
        return Signature.build(addr=clog2(self.S), data=self.b)

    def build_call_graph(self, ssa):
        if self.model == "unit":
            return {}
        return {CSwap(self.b): self.S}            # swap network: S controlled b-bit swaps

    def my_static_costs(self, cost_key):
        return NotImplemented


@attrs.frozen
class WalkStep(Bloq):
    """One MNRS step (update U + check C) of the CL21 FindAllSolutions walk."""
    r: int
    S: int
    qracm: str = "qroam"     # qram | qroam | qrom  (classical bucket data)
    qraqm: str = "circuit"   # unit | circuit       (vertex data)

    @cached_property
    def signature(self) -> Signature:
        return Signature.build(vertex=self.S * (B_BITS + clog2(self.r)))

    def build_call_graph(self, ssa):
        cnt = 2 * clog2(self.S)
        ds = clog2(self.S)
        return {
            Equals(QUInt(clog2(self.r))): ds,                           # membership probe for the coin
            QRAQMAccess(self.S, B_BITS + clog2(self.r), self.qraqm): 3 * ds,   # probe + delete + insert
            PopcountTest(): 2 * U_TESTS,                                # remove + insert contributions
            Add(QUInt(cnt)): 2,                                         # pair counter
            LessThanConstant(cnt, 1): 1,                                # check: counter > 0
        }


def step_cost(r: int, S: int, qracm: str, qraqm: str) -> dict:
    gc = get_cost_value(WalkStep(r, S, qracm, qraqm), QECGatesCost())
    lk = lookup_cost(r, B_BITS, qracm)                                 # compute + uncompute
    tof = toff(gc) + lk["toffoli"]
    qubits = 2 * S * (B_BITS + clog2(r)) + 2 * B_BITS + lk["ancilla"] + 4 * clog2(S) + 64   # data + radix-tree overhead
    # depth: popcounts in parallel (log-depth adder trees), lookups and swap networks sequential-ish
    pc_depth = sum(range(1, clog2(B_BITS) + 1))
    sw_depth = 3 * clog2(S) * (clog2(S) if qraqm == "unit" else 2 * clog2(S))   # log-depth swap networks
    depth = lk["depth"] + 2 * pc_depth + sw_depth + 2 * clog2(r) + 2 * clog2(S)
    return dict(toffoli=tof, qubits=qubits, depth=depth, lookup_toffoli=lk["toffoli"],
                popcount_toffoli=2 * U_TESTS * toff(get_cost_value(PopcountTest(), QECGatesCost())))


def estimate(d: int, qracm: str, qraqm: str) -> dict:
    lN = 0.2075 * d
    c, c1, zeta = 0.3696, 0.2384, 0.1313
    r, S = 2 ** round(c * lN), 2 ** round(c1 * lN)
    st = step_cost(r, S, qracm, qraqm)
    l_fas = (1 - zeta) * lN                         # number of FindAllSolutions calls
    l_steps = l_fas + math.log2(2 * S)              # setup ~ S lookups + S walk steps per call
    # Grover-in-bucket (Laarhoven, c = 0.2782): N^(1+c) iterations over buckets of N^c
    cg = 0.2782
    rg = 2 ** round(cg * lN)
    gi = iteration_cost(rg, B_BITS, K_THR, qracm)
    l_grover = (1 + cg) * lN
    return dict(
        d=d, qracm=qracm, qraqm=qraqm,
        log2_bucket=math.log2(r), log2_vertex=math.log2(S),
        walk_step_toffoli=st["toffoli"], walk_step_depth=st["depth"], walk_logical_qubits=st["qubits"],
        log2_walk_steps=l_steps, log2_walk_toffoli=l_steps + math.log2(st["toffoli"]),
        log2_walk_depth=l_steps + math.log2(st["depth"]),
        log2_classical_bucketing=(1 + c - zeta) * lN,
        grover_iter_toffoli=gi["toffoli"], grover_logical_qubits=gi["qubits"],
        log2_grover_iters=l_grover, log2_grover_toffoli=l_grover + math.log2(gi["toffoli"]),
        log2_bdgl_ops=0.2925 * d + math.log2(1 + 2 * B_BITS / 64),   # classical: popcount ~ b/64 words + bookkeeping
    )


def main():
    ap = argparse.ArgumentParser(description="CL21 quantum-walk sieve vs Grover-in-bucket, Qualtran costs")
    ap.add_argument("--dims", type=int, nargs="+", default=[60, 80, 100, 150, 200, 300, 406])
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for d in a.dims:
        for qracm in ("qram", "qroam"):
            for qraqm in ("unit", "circuit"):
                r = estimate(d, qracm, qraqm)
                rows.append(r)
                print(f"d={d:3d} QRACM={qracm:5s} QRAQM={qraqm:7s} | walk: step {r['walk_step_toffoli']:.3g} Tof, "
                      f"{r['walk_logical_qubits']:.3g} qubits, total 2^{r['log2_walk_toffoli']:.1f} Tof "
                      f"| Grover-in-bucket 2^{r['log2_grover_toffoli']:.1f} Tof ({r['grover_logical_qubits']:.3g} qubits) "
                      f"| BDGL 2^{r['log2_bdgl_ops']:.1f} ops", flush=True)
    path = os.path.join(a.out, "qwalk_vs_grover.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    main()
