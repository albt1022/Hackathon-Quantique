"""Qualtran cost of one Grover iteration (popcount oracle, n = 255) under three data-loading
models, and the physical cost of one full Grover search on a surface code (GE19-style).
Same functions as the 'qualtran' and 'crypto' stages of ../experiments/run_all.py.
Cat-qubit (Alice & Bob Felis) costing of the same circuits: felis_grover_cost.py.
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from qsieve.qualtran_oracle import iteration_cost            # noqa: E402
from qsieve.physical import grover_search_resources          # noqa: E402

print(f"{'log2N':>5} {'model':>6} {'Toffoli/it':>11} {'qubits':>10} {'Tof-depth':>10} | one search: {'phys. qubits':>12} {'time (s)':>10}")
for m in (20, 30, 40):
    for model in ("qram", "qroam", "qrom"):
        it = iteration_cost(2 ** m, 255, 85, model)
        s = grover_search_resources(2 ** m, 255, it)
        pq = s.get("physical_qubits", float("nan")); t = s.get("seconds", float("nan"))
        print(f"{m:5d} {model:>6} {it['toffoli']:11.3g} {it['qubits']:10.3g} {it['toffoli_depth']:10.3g} | {pq:12.3g} {t:10.3g}")
