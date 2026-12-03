# Qualtran resource estimates (Grover sieving)

- `../qsieve/qualtran_oracle.py` builds one Grover iteration from Qualtran bloqs:
  - data loading: unit-cost QRAM, `QROAMClean` or `QROM`;
  - XOR with h(u), `HammingWeightCompute`, `LessThanConstant`, uncompute;
  - diffusion.

  The fast costing for large N is validated against full decomposition (max |ΔToffoli| = 0).
- `../qsieve/physical.py` holds the surface-code volume model (GE19-style, p = 10⁻³, 1 µs cycle, 10 µs reaction) and a cross-check against Qualtran's Gidney–Fowler model.
- `../qsieve/asymptotics.py` extrapolates to cryptographic d (AllPairs/NV, AGPS20 conventions).
- `felis_grover_cost.py` handles Alice & Bob cat qubits:
  - part 1: a reduced sieve instance built from a Qualtran QROAM, run on the Felis logical emulator;
  - part 2: our full-size Qualtran costs priced with the emulator's gate time and logical error.

  It needs `qiskit-alice-bob-provider` and `qualtran`.

```bash
python run_qualtran.py                 # iteration costs and one-search physical costs, ~10 s
python felis_grover_cost.py            # Felis emulator (~2,000 shots per backend)
python ../experiments/run_all.py --stages qualtran,crypto,figures,summary
```

Key numbers (popcount n = 255):

| log₂N | model | Toffoli / iteration | logical qubits | one search, physical (surface code) |
|---|---|---|---|---|
| 20 | QRAM | 273 | 540 | 1.1·10⁶ qubits, 1 s |
| 20 | QROAM | 3.5·10⁴ | 1.7·10⁴ | 3.7·10⁷ qubits, 7.6 min |
| 40 | QROAM | 3.6·10⁷ | 1.7·10⁷ | 1.1·10¹¹ qubits, 26 yr |

Cat qubits (Felis model) give no advantage at any dimension. Even in the most favourable compilation, the quantum search is ×2.4·10⁵ to ×7·10⁵ slower than one classical core.

`results/`: `qualtran_iteration.csv`, `qualtran_validation.csv`, `single_search_physical.csv`, `nv_crypto.csv`, `crossovers.json`, `assumptions.json`, and figures 4–6.
