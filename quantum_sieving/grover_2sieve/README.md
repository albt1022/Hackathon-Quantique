# Grover 2-sieve (pair sieve)

An instrumented Gauss sieve (Micciancio–Voulgaris) on q-ary lattices, d = 24–52. Every pair-reduction search is evaluated on the **identical** instance by:
- a classical random-order scan;
- ideal Grover (M known);
- realistic BBHT Grover (M unknown, budget 4.5√N, misses recorded).

Quantum costs are exact measurement statistics (sin² law), checked against a statevector in `../tests/`.

Code: `../qsieve/sieve.py`, `../qsieve/search.py`, `../qsieve/lattice.py`; G6K baseline in `../qsieve/g6k_baseline.py`.

```bash
python run_grover_2sieve.py --dims 24 28 32 36                       # quick look, ~1 min
python ../experiments/run_all.py --stages sieve,g6k,figures,summary  # full run, ~25 min
```

Results (full run, 4 lattices per d, 100 % exact-SVP success):
- Queries grow as 2^0.446d (classical scan) vs 2^0.363d (BBHT), 2^0.345d (M known).
- Query speed-up: ×2.9 at d = 24, ×13.7 at d = 52.
- G6K on the same lattices: gauss 1.5 s at d = 52 (1 thread).

`results/`: `sieve_runs.csv`, `search_log_d44.csv`, `g6k_runs.csv`, and the figures `queries_vs_dim.png`, `per_search_scaling.png`, `fig7_g6k_baseline.png`.
