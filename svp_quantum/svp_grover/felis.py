"""Alice & Bob Felis: cost model + local emulator runs.

The Felis provider (qiskit-alice-bob-provider <= 3.5.0) has no standalone
resource-estimator endpoint.  What it *does* ship is the logical cat-qubit
processor model used by its EMU:*:LOGICAL_* backends
(`processor/logical_cat.py`, after Gouzien et al., arXiv:2302.06639):

    every native gate (X, Z, H, CX, CCX, ...) and every idle slot lasts one
    repetition-code cycle  tau = 5 d / kappa_2,
    per logical qubit per cycle  p_X = d (d-1) e^{-2 nbar},
                                 p_Z = 0.056 d (nbar^0.86 kappa_1/kappa_2 / 0.013)^{(d+1)/2}.

We import those exact functions from the installed provider, so the estimate
uses A&B's own model, and we use the provider's backends to run (small)
circuits end-to-end.  Full-size estimates = our exact ASAP cycle count x tau,
with (d, nbar) re-tuned so that Q * cycles * (p_X + p_Z) <= error budget.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from qiskit_alice_bob_provider.processor.logical_cat import (
    _discrete_gate_time,
    _logical_bit_flip_error,
    _logical_phase_flip_error,
)


@dataclass
class FelisHW:
    name: str
    kappa_1: float          # Hz
    kappa_2: float          # Hz
    distance: int           # preset code distance
    nbar: float             # preset mean photon number
    nbar_max: float = 19.0  # flag anything above as extrapolation

    @property
    def ratio(self):
        return self.kappa_1 / self.kappa_2


PRESETS = {
    # the two noisy logical presets of the Felis local provider
    "EARLY": FelisHW("EMU:15Q:LOGICAL_EARLY", 100, 100_000, 13, 7),
    "TARGET": FelisHW("EMU:40Q:LOGICAL_TARGET", 100, 10_000_000, 15, 19),
    # what-if: 10x faster cycles and 10x better kappa_1/kappa_2 than TARGET
    "TARGET_x10": FelisHW("what-if (k2=1e8, k1/k2=1e-6)", 100, 100_000_000, 15, 19),
}


def cycle_time(d: int, hw: FelisHW) -> float:
    return _discrete_gate_time(d=d, k2=hw.kappa_2)


def p_cycle(d: int, nbar: float, hw: FelisHW) -> float:
    return _logical_bit_flip_error(d=d, nbar=nbar) + _logical_phase_flip_error(
        d=d, nbar=nbar, k1=hw.kappa_1, k2=hw.kappa_2)


def best_nbar(d: int, hw: FelisHW, target_p: float | None = None):
    """Smallest nbar meeting target_p at distance d (or the p-minimising nbar)."""
    grid = [4 + 0.1 * i for i in range(0, 1200)]          # 4 .. 124
    ps = [p_cycle(d, nb, hw) for nb in grid]
    i_min = min(range(len(grid)), key=lambda i: ps[i])
    if target_p is None:
        return grid[i_min], ps[i_min]
    for i in range(i_min + 1):
        if ps[i] <= target_p:
            return grid[i], ps[i]
    return None


def tune_code(qubit_cycles: float, hw: FelisHW, budget: float = 0.01, d_max: int = 301):
    """Smallest odd d (then smallest nbar) with qubit_cycles * p <= budget."""
    target = budget / max(qubit_cycles, 1.0)
    for d in range(3, d_max + 1, 2):
        r = best_nbar(d, hw, target)
        if r is not None:
            return d, r[0], r[1]
    return None


def physical_cats(logical_qubits: int, d: int, routing: float = 0.5) -> float:
    """Repetition code: d data cats + (d-1) ancilla cats per logical qubit,
    +50% routing (same convention as our previous GE19/Felis tables)."""
    return logical_qubits * (2 * d - 1) * (1 + routing)


def estimate(logical_qubits: int, cycles_per_iter: int, iterations: float,
             hw: FelisHW, budget: float = 0.01, fixed_code: bool = False) -> dict:
    """Wall-clock time and footprint of one Grover search on Felis."""
    total_cycles = cycles_per_iter * max(iterations, 1)
    qc = logical_qubits * total_cycles
    if fixed_code:
        d, nbar = hw.distance, hw.nbar
        p = p_cycle(d, nbar, hw)
    else:
        r = tune_code(qc, hw, budget)
        if r is None:
            return dict(feasible=False)
        d, nbar, p = r
    tau = cycle_time(d, hw)
    exp_err = qc * p
    return dict(
        feasible=True, d=d, nbar=round(nbar, 1), p_cycle=p, tau_s=tau,
        seconds=total_cycles * tau, total_cycles=total_cycles,
        qubit_cycles=qc, expected_errors=exp_err,
        p_no_error=math.exp(-exp_err) if exp_err < 700 else 0.0,
        physical_cats=physical_cats(logical_qubits, d),
        nbar_extrapolated=nbar > hw.nbar_max,
    )


# ---------------------------------------------------------------- emulator
def run_on_felis(qc, backend_name: str = "EMU:40Q:LOGICAL_TARGET", shots: int = 200,
                 method: str = "matrix_product_state", seed: int = 1, **backend_kw):
    """Transpile + schedule with the Felis local backend, then simulate.

    The oracle is a classical reversible circuit acting on a small search
    register, so the state has Schmidt rank <= 2^(search qubits) across any cut:
    Aer's MPS method simulates the 40-70 qubit circuits exactly."""
    from qiskit import transpile
    from qiskit_alice_bob_provider import AliceBobLocalProvider

    prov = AliceBobLocalProvider()
    kw = dict(backend_kw)
    kw.setdefault("n_qubits", qc.num_qubits)
    backend = prov.get_backend(backend_name, **kw)
    tq = transpile(qc, backend, optimization_level=0)
    job = backend.run(tq, shots=shots, method=method, seed_simulator=seed)
    counts = job.result().get_counts()
    return counts, tq, backend
