"""Literature exponents and a concrete AllPairs (Nguyen–Vidick) cost model vs. dimension.

Exponents are log2(time)/d, suppressing o(d) terms. Sources are in the project folder:
  AGPS20 = Albrecht, Gheorghiu, Postlethwaite, Schanck, ePrint 2019/1161 (ASIACRYPT 2020)
  CL21   = Chailloux, Loyer, ePrint 2021/570 (ASIACRYPT 2021)
  EKdW25 = Engelberts, Chen, Gilani, van Hoof, Jeffery, de Wolf, ePrint 2025/2189 (CRYPTO 2026)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import C, popcount_rates
from .physical import classical_popcount_ops, classical_inner_product_ops, volume_model, DEFAULT


@dataclass(frozen=True)
class Exponent:
    algorithm: str
    k: int
    model: str              # 'classical' | 'quantum (QRAM)' | 'quantum (QRAM cost N^1/3)'
    time: float
    memory: float
    qram: float | None
    qmem: float | None
    source: str


EXPONENTS = [
    Exponent("NV / AllPairs", 2, "classical", 0.4150, 0.2075, None, None, "AGPS20 §6.1"),
    Exponent("NV / AllPairs + Grover", 2, "quantum (QRAM)", 0.3112, 0.2075, 0.2075, None, "AGPS20 §6.1"),
    Exponent("NV + Grover, QRAM cost N^1/3", 2, "quantum (QRAM cost N^1/3)", 0.3800, 0.2075, 0.2075, None, "AGPS20 §7.1"),
    Exponent("bgj1 / RandomBucket", 2, "classical", 0.3494, 0.2075, None, None, "AGPS20 §6.2"),
    Exponent("bgj1 + Grover", 2, "quantum (QRAM)", 0.3013, 0.2075, None, None, "AGPS20 §6.2"),
    Exponent("BDGL / ListDecoding", 2, "classical", 0.2925, 0.2075, None, None, "BDGL16 (via CL21, EKdW25)"),
    Exponent("BDGL + Grover (Laarhoven)", 2, "quantum (QRAM)", 0.2653, 0.2075, 0.0578, 0.0, "Laa16 (via CL21 Fig. 5)"),
    Exponent("BDGL + Grover, QRAM cost N^1/3", 2, "quantum (QRAM cost N^1/3)", 0.2849, 0.2075, None, None, "AGPS20 / CL21"),
    Exponent("Quantum random walk", 2, "quantum (QRAM)", 0.2570, 0.2075, 0.0767, 0.0495, "CL21 Thm 1"),
    Exponent("Quantum random walk, QRAM cost N^1/3", 2, "quantum (QRAM cost N^1/3)", 0.2826, 0.2075, 0.0767, 0.0495, "CL21 Cor. 1"),
    Exponent("Quantum walk (BCSS23)", 2, "quantum (QRAM)", 0.2563, 0.2075, None, None, "BCSS23 (via EKdW25 Tab. 1)"),
    Exponent("3-tuple sieve", 3, "classical", 0.3383, 0.1887, None, None, "CL23 (via EKdW25 Tab. 1)"),
    Exponent("3-tuple + AA (CL23)", 3, "quantum (QRAM)", 0.3098, 0.1887, None, None, "CL23 (via EKdW25 Tab. 1)"),
    Exponent("3-tuple, nested AA", 3, "quantum (QRAM)", 0.2846, 0.1887, None, None, "EKdW25 main result"),
    Exponent("4-tuple sieve", 4, "classical", 0.3766, 0.1724, None, None, "HKL18 (via EKdW25 Tab. 1)"),
    Exponent("4-tuple + AA", 4, "quantum (QRAM)", 0.3178, 0.1724, None, None, "KMPM19 (via EKdW25 Tab. 1)"),
]


def nv_cost_curves(d: int, n: int = 511, k: int | None = None, iteration_cost=None,
                   models=("qram", "qroam", "qrom"), assumptions=DEFAULT) -> dict:
    """AllPairs NNS cost in dimension d, AGPS20 §6.1 conventions:
       classical  : (c_ip * Pr[pass] + c_pc) * N^2/2       [eq. 9]   (RAM instructions)
       quantum    : 11/15 * N^{3/2} * (Toffoli per G(g))    [eq. 10/11, R_{f∩g} neglected]
       with N = 2 / ((1-eta) C_d(pi/3)).
    Quantum is reported as logical Toffolis and as GE19-style physical spacetime volume
    (physical qubit-cycles) for the whole NNS, assuming the N^{3/2} work is spread over
    sequential Grover searches of size ~N each (one per list vector)."""
    from .qualtran_oracle import iteration_cost as _it
    iteration_cost = iteration_cost or _it
    k = int(n / 3) if k is None else k
    pr = popcount_rates(d, n, k)
    N = 2.0 / ((1 - pr["eta"]) * C(d, math.pi / 3))
    c_pc, c_ip = classical_popcount_ops(n), classical_inner_product_ops(d)
    out = dict(d=d, n=n, k=k, eta=pr["eta"], pass_rate=pr["pass_rate"], log2_N=math.log2(N),
               log2_classical=math.log2((c_ip * pr["pass_rate"] + c_pc) * N * N / 2),
               log2_classical_queries=math.log2(N * N / 2),
               log2_quantum_queries=math.log2(11 / 15 * N ** 1.5))
    Npow = 2 ** math.ceil(math.log2(N))
    for m in models:
        it = iteration_cost(Npow, n, k, m)
        tot_tof = 11 / 15 * N ** 1.5 * it["toffoli"]
        out[f"log2_toffoli_{m}"] = math.log2(tot_tof)
        out[f"qubits_{m}"] = it["qubits"]
        # one search of ~N items: 1/2 sqrt(N) iterations; N such searches
        one = volume_model(0.5 * math.sqrt(N) * it["toffoli"], 0.5 * math.sqrt(N) * it["toffoli_depth"],
                           it["qubits"], assumptions)
        searches = 22 / 15 * N   # so that searches * 1/2 sqrt(N) = 11/15 N^{3/2}
        out[f"log2_ge19_{m}"] = math.log2(searches * one["spacetime_volume"]) if math.isfinite(one["spacetime_volume"]) else float("inf")
        out[f"code_distance_{m}"] = one["code_distance"]
        out[f"search_seconds_{m}"] = one["seconds"]
        out[f"physical_qubits_{m}"] = one["physical_qubits"]
    return out
