"""Grover-accelerated 2-sieve (pair sieve): classical scan vs Grover on identical searches.

Runs the instrumented Gauss sieve (qsieve.sieve.GaussSieve) driven by the realistic Grover
backend (BBHT, unknown number of solutions); the classical scan and ideal Grover (M known)
are costed as shadows on exactly the same searches. Full pipeline: ../experiments/run_all.py.
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from qsieve.lattice import qary_instance            # noqa: E402
from qsieve.sieve import GaussSieve                 # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--dims", type=int, nargs="+", default=[24, 28, 32, 36])
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
print(f"{'d':>3} {'SVP ok':>6} {'classical ip':>13} {'Grover (M known)':>17} {'Grover BBHT':>12} {'speed-up':>9}")
for d in a.dims:
    r = GaussSieve(qary_instance(d, a.seed), driver="grover_bbht", seed=a.seed,
                   shadows=("classical", "grover_knownM")).run()
    c, gk, gb = r.costs["classical"]["ip"], r.costs["grover_knownM"]["G"], r.costs["grover_bbht"]["G"]
    print(f"{d:3d} {str(r.success):>6} {c:13.3g} {gk:17.3g} {gb:12.3g} {c / gb:8.1f}x")
