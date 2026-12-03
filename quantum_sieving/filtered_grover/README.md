# Filtered Grover (AGPS20 Algorithm 2)

Grover on the cheap popcount (SimHash XOR) filter, nested inside amplitude amplification on the exact inner-product test. It is compared with the classical G6K-style filtered scan (popcount every candidate, inner product only on filter hits), on identical sieve searches.

Code: `grover_filtered` and `classical_filtered` in `../qsieve/search.py`; filter geometry in `../qsieve/geometry.py` (AGPS20 doctests reproduced in `../tests/`).

```bash
python run_filtered_grover.py --dims 24 28 32 36   # also prints the statevector check of the sin² law
```

Result (full run): filtered Grover is the cheapest quantum variant, at 2^0.327d queries (2^0.442d classical filtered). Priced at d = 52:
- classical popcount sieve: 2^38.9 RAM operations;
- filtered Grover: 2^34.8 logical Toffolis with unit-cost QRAM, 2^35.3 with QROAM, 2^36.3 with QROM.

`results/`: `sieve_runs.csv` (columns `grover_popcount_*`, `classical_popcount_*`) and `fig3_priced_small_dims.png`.
