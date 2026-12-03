"""Physical-level estimates: surface code (Qualtran's Gidney–Fowler CCZ2T model and a
transparent GE19-style volume model), wall-clock, and classical comparison costs.

All constants that encode a technology assumption live in `Assumptions` so they can be
changed in one place and are printed with every result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

from qualtran.resource_counting import GateCounts
from qualtran.surface_code import (
    get_ccz2t_costs_from_grid_search, SimpleDataBlock, CCZ2TFactory,
)


@dataclass(frozen=True)
class Assumptions:
    # ---- quantum hardware (Gidney–Ekerå 2019 / Gidney–Fowler 2019 conventions)
    phys_err: float = 1e-3            # physical gate error rate
    p_threshold: float = 1e-2         # surface-code threshold in the p_L heuristic
    cycle_time_us: float = 1.0        # surface-code cycle
    reaction_time_us: float = 10.0    # measure -> decode -> feed-forward latency (per Toffoli layer)
    error_budget: float = 0.01        # allowed failure probability per Grover search
    routing_overhead: float = 0.5
    # ---- classical hardware
    classical_popcounts_per_s: float = 1e9      # per core, 256-bit XOR+popcount (AVX2-class CPU), order of magnitude
    classical_word_bits: int = 32               # AGPS20 inner-product precision
    # ---- reporting
    def as_dict(self):
        return asdict(self)


DEFAULT = Assumptions()


# ------------------------------------------------------------------ classical RAM costs (AGPS20 §4.2-4.3)

def classical_popcount_ops(n: int) -> int:
    """RAM instructions for one XOR-popcount + threshold on n bits: 6n - 4l - 5 (AGPS20 §4.2)."""
    l = math.ceil(math.log2(n))
    return 6 * n - 4 * l - 5


def classical_inner_product_ops(d: int, word: int = 32) -> int:
    """~ word^2 d AND instructions (schoolbook multiplications, AGPS20 §4.3)."""
    return word * word * d


# ------------------------------------------------------------------ surface code

def p_logical(delta: int, a: Assumptions = DEFAULT) -> float:
    """Logical error per logical qubit per code cycle, Fowler et al. heuristic."""
    return 0.1 * (a.phys_err / a.p_threshold) ** ((delta + 1) / 2)


def volume_model(toffoli: float, toffoli_depth: float, logical_qubits: float,
                 a: Assumptions = DEFAULT, factories: int | None = None) -> dict:
    """GE19-style estimate. Time is the max of (i) reaction-limited depth and (ii)
    magic-state throughput with `factories` CCZ factories (default: enough to match
    the reaction-limited rate, capped at 1000). Distance chosen so the whole run fails
    with probability <= error_budget. Returns physical qubits, wall-clock seconds and
    spacetime volume in physical-qubit-cycles (the 'GE19' metric of AGPS20 assigns
    ~delta^2 classical decoding operations per logical qubit per layer)."""
    # factory: Gidney–Fowler CCZ factory, ~ 5.5*d cycles per CCZ, footprint ~ 12*d x 8*d (rough)
    for delta in range(3, 201, 2):
        cyc_per_layer = max(delta, a.reaction_time_us / a.cycle_time_us)
        t_reaction = toffoli_depth * cyc_per_layer
        if factories is None:
            f = max(1, min(1000, math.ceil(toffoli * 5.5 * delta / max(t_reaction, 1.0))))
        else:
            f = factories
        t_factory = toffoli * 5.5 * delta / f
        cycles = max(t_reaction, t_factory)
        fail = logical_qubits * cycles * p_logical(delta, a)
        if fail <= a.error_budget:
            data_phys = logical_qubits * 2 * delta ** 2 * (1 + a.routing_overhead)
            fac_phys = f * (12 * delta) * (8 * delta)
            phys = data_phys + fac_phys
            return dict(code_distance=delta, factories=f, physical_qubits=phys, cycles=cycles,
                        seconds=cycles * a.cycle_time_us * 1e-6, spacetime_volume=phys * cycles,
                        failure_prob=fail)
    return dict(code_distance=float("inf"), factories=0, physical_qubits=float("inf"), cycles=float("inf"),
                seconds=float("inf"), spacetime_volume=float("inf"), failure_prob=1.0)


def qualtran_physical(toffoli: float, logical_qubits: int, a: Assumptions = DEFAULT) -> dict:
    """Qualtran's Gidney–Fowler CCZ2T model (single factory, serial Toffolis),
    grid-searched over factory and data distances (extended up to d=61)."""
    data_blocks = [SimpleDataBlock(data_d=d, routing_overhead=a.routing_overhead) for d in range(7, 63, 2)]
    factories = [CCZ2TFactory(distillation_l1_d=l1, distillation_l2_d=l2)
                 for l1 in range(7, 25, 2) for l2 in range(l1 + 2, 45, 2)]
    best, fac, db = get_ccz2t_costs_from_grid_search(
        n_logical_gates=GateCounts(toffoli=int(toffoli)), n_algo_qubits=int(logical_qubits),
        phys_err=a.phys_err, error_budget=a.error_budget, cycle_time_us=a.cycle_time_us,
        factory_iter=factories, data_block_iter=data_blocks)
    return dict(physical_qubits=best.footprint, seconds=best.duration_hr * 3600,
                failure_prob=best.failure_prob, data_d=db.data_d,
                factory=(fac.distillation_l1_d, fac.distillation_l2_d))


# ------------------------------------------------------------------ one search, side by side

def grover_search_resources(N: int, n: int, iteration: dict, a: Assumptions = DEFAULT,
                            iterations: float | None = None) -> dict:
    """Resources for ONE Grover search over N items (expected ~ sqrt(N) iterations as in
    AGPS20 Prop. 1 with Q = 1: 1/2 sqrt(N/Q) G(g) applications)."""
    it = iterations if iterations is not None else 0.5 * math.sqrt(N)
    tof = it * iteration["toffoli"]
    depth = it * iteration["toffoli_depth"]
    vm = volume_model(tof, depth, iteration["qubits"], a)
    return dict(iterations=it, toffoli=tof, toffoli_depth=depth, logical_qubits=iteration["qubits"], **vm)


def classical_search_resources(N: int, n: int, d: int, pass_rate: float, a: Assumptions = DEFAULT) -> dict:
    """ONE classical filtered scan over N items: N popcounts + pass_rate*N inner products."""
    ops = N * classical_popcount_ops(n) + N * pass_rate * classical_inner_product_ops(d, a.classical_word_bits)
    seconds = N / a.classical_popcounts_per_s * (1 + pass_rate * classical_inner_product_ops(d) / classical_popcount_ops(n))
    return dict(ram_ops=ops, seconds_one_core=seconds)
