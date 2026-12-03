"""Filtered Grover (AGPS20 Algorithm 2): Grover on the popcount filter nested inside
amplitude amplification on the exact inner-product test, vs the classical G6K-style
filtered scan, on identical sieve searches. Also checks the exact success law against a
brute-force statevector (the basis of every quantum cost in this repository).
"""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from qsieve.lattice import qary_instance                                   # noqa: E402
from qsieve.sieve import GaussSieve                                        # noqa: E402
from qsieve.search import grover_success_prob, statevector_grover          # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--dims", type=int, nargs="+", default=[24, 28, 32, 36])
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

marked = np.zeros(64, bool); marked[[3, 17, 40]] = True
for j in range(4):
    print(f"statevector check, N=64, M=3, j={j}: exact law {grover_success_prob(64, 3, j):.12f} "
          f"vs statevector {statevector_grover(marked, j):.12f}")
print(f"\n{'d':>3} {'SVP ok':>6} {'cl. popcounts':>14} {'cl. inner prod':>15} {'Grover(g) it.':>14} {'AA refl. (f)':>13}")
for d in a.dims:
    r = GaussSieve(qary_instance(d, a.seed), driver="grover_popcount", seed=a.seed,
                   shadows=("classical_popcount",)).run()
    cp, gp = r.costs["classical_popcount"], r.costs["grover_popcount"]
    print(f"{d:3d} {str(r.success):>6} {cp['pc']:14.3g} {cp['ip']:15.3g} {gp['Gg']:14.3g} {gp['Rfg']:13.3g}")
