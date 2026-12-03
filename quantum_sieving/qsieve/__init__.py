"""qsieve: a reproducible simulator comparing classical and Grover-accelerated
pair-reduction inside lattice sieves (Gauss/NV-style), with Qualtran-based
fault-tolerant resource estimates.

Modules
-------
geometry        spherical caps, popcount (SimHash) filter probabilities [AGPS20 §5]
lattice         q-ary lattice generation, LLL/BKZ, exact SVP ground truth (fpylll)
search          classical / Grover / BBHT / filtered-Grover search on *identical* instances
sieve           instrumented Gauss sieve with pluggable search backend
qualtran_oracle Qualtran bloqs for the Grover iteration (QRAM/QROM/QROAM + popcount)
physical        surface-code (Gidney–Fowler) physical estimates, wall-clock, crossovers
asymptotics     literature exponents + NV/AllPairs cost model vs. dimension
g6k_baseline    G6K classical baseline (optional dependency)
"""
__version__ = "0.1.0"
