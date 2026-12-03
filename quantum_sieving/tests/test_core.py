"""Run with:  python -m pytest -q tests/"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qsieve.geometry import C, A, pf
from qsieve.search import (Instance, statevector_grover, grover_success_prob, BACKENDS,
                           classical_scan_expected, find_all)


# ---------------------------------------------------------------- geometry vs AGPS20 doctests
def test_cap_and_density_match_agps20():
    assert C(80, math.pi / 3) == pytest.approx(1.0042233739846629e-6, rel=1e-9)
    assert A(80, math.pi / 3) == pytest.approx(4.7395659506025816e-5, rel=1e-9)


def test_popcount_pass_probability_matches_agps20():
    # AGPS20's pf(d, n, k) counts wt <= k-1 (their betainc convention); ours counts wt <= k.
    assert pf(80, 128, 39) == pytest.approx(3.1063713572376122e-4, rel=1e-6)
    assert pf(80, 128, 39, 0.0, math.pi / 3) == pytest.approx(3.3598092589552732e-7, rel=1e-5)
    assert pf(80, 128, 39, math.pi / 3, math.pi) == pytest.approx(3.1030115479786595e-4, rel=1e-6)


# ---------------------------------------------------------------- Grover simulation is exact
@pytest.mark.parametrize("N,M", [(64, 1), (256, 3), (1024, 17)])
def test_grover_formula_equals_statevector(N, M):
    rng = np.random.default_rng(N + M)
    mk = np.zeros(N, bool)
    mk[rng.choice(N, M, replace=False)] = True
    for j in range(0, 30, 3):
        assert statevector_grover(mk, j) == pytest.approx(grover_success_prob(N, M, j), abs=1e-12)


def test_classical_scan_expectation():
    rng = np.random.default_rng(0)
    N, M = 500, 4
    mk = np.zeros(N, bool); mk[:M] = True
    costs = [BACKENDS["classical"](Instance(mk), rng)[1].ip for _ in range(4000)]
    assert np.mean(costs) == pytest.approx(classical_scan_expected(N, M), rel=0.05)


def test_bbht_sqrt_scaling_and_correctness():
    rng = np.random.default_rng(1)
    for N in (256, 4096):
        mk = np.zeros(N, bool); mk[rng.integers(N)] = True
        res = [BACKENDS["grover_bbht"](Instance(mk), rng) for _ in range(800)]
        assert all(i is None or mk[i] for i, _ in res)                       # never returns a wrong answer
        mean_it = np.mean([c.G for _, c in res])
        assert mean_it < 4.5 * math.sqrt(N)                                  # BBHT98 Thm 3 bound
        assert np.mean([c.found for _, c in res]) > 0.97


def test_find_all_returns_all_marked():
    rng = np.random.default_rng(2)
    mk = np.zeros(300, bool); mk[[3, 50, 299]] = True
    for b in ("classical", "grover_knownM", "grover_bbht"):
        found, _ = find_all(BACKENDS[b], Instance(mk), rng)
        assert set(found) <= {3, 50, 299}
    found, _ = find_all(BACKENDS["grover_knownM"], Instance(mk), rng)
    assert set(found) == {3, 50, 299}


# ---------------------------------------------------------------- sieve end-to-end
def test_sieve_finds_shortest_vector_both_drivers():
    from qsieve.lattice import qary_instance
    from qsieve.sieve import GaussSieve
    inst = qary_instance(30, seed=3)
    for drv in ("classical", "grover_bbht"):
        r = GaussSieve(inst, driver=drv, seed=3).run()
        assert r.success and r.shortest_sq == inst.lambda1_sq


# ---------------------------------------------------------------- Qualtran
def test_fast_costing_matches_full_decomposition():
    from qsieve.qualtran_oracle import iteration_cost, grover_iteration_summary
    for m in (8, 12):
        for model in ("qram", "qrom", "qroam"):
            assert iteration_cost(2 ** m, 127, 42, model)["toffoli"] == \
                grover_iteration_summary(2 ** m, 127, 42, model)["toffoli_eq"]


def test_qram_iteration_is_linear_in_n_not_N():
    from qsieve.qualtran_oracle import iteration_cost
    a, b = iteration_cost(2 ** 20, 255, 85, "qram"), iteration_cost(2 ** 40, 255, 85, "qram")
    assert b["toffoli"] - a["toffoli"] == pytest.approx(20, abs=2)   # only the reflection grows (1 AND / index qubit)
    assert a["toffoli"] < 3 * 255 - 5                                 # cheaper than AGPS20's 3n-5 (measurement-based uncompute)
