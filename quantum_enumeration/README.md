# Quantum enumeration (Montanaro backtracking / Aono–Nguyen–Shen)

A quantum walk on the enumeration **tree**: poly(n) qubits, no QRAM. It is the structured counterpart of unstructured Grover SVP search (`../svp_quantum/`).

- `qenum.py`, `enum_tree.c` hold the padded Schnorr–Euchner tree (exact C counter for n ≤ 48, Gaussian-heuristic profile beyond) and the reversible walk step R_B R_A:
  - thermometer encoding;
  - fixed-point GSO predicate;
  - child centres;
  - Montanaro diffusion.

  It is counted gate by gate (ASAP schedule, Felis native gates) and verified on basis states against float GSO.
- `run_qenum.py` is the pipeline. It does classical fpylll enumeration, quantum walk-step counts, Felis cat-qubit costing (1 % budget) and crossovers.
- The shared `svp_grover` package (oracle arithmetic, lattices, Felis model) is imported from `../svp_quantum/`.

```bash
pip install qiskit-alice-bob-provider fpylll cysignals pandas matplotlib
python run_qenum.py                              # ~25 min, writes results/
python run_qenum.py --dims 24 32 40 --seeds 1    # quick check
```

Results (Felis TARGET hardware):
- Crossover against classical enumeration on one core: n ≈ 101 (optimistic walk count), reached after about 10^17.4 s with 4.9·10⁶ physical cats and n̄ ≈ 37.
- Conservative walk count: n ≈ 114.
- Quantum enumeration beats Grover over the coefficient box from n ≈ 18.

`results/`: `qenum_per_instance*.csv`, `qenum_summary_median_by_n.csv`, `qenum_crossover.json`, `qenum_vs_classical.png`. `summary_median_by_n.csv` is copied from `../svp_quantum/results/` for the Grover curve.

Costing note: the walk step is counted with our own exact gate counter (Felis native gates), not with Qualtran. Qualtran was used for the sieving and walk-sieve estimates.
