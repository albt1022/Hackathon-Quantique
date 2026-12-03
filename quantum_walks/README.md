# Quantum walks for lattice sieving

New on 3 Dec 2026. These are quantum-walk *sieving* algorithms (Chailloux–Loyer 2021, CL21). They are a different family from Grover sieving (`../quantum_sieving/`) and from quantum enumeration (`../quantum_enumeration/`, a quantum walk on a tree).

## 1. Qualtran estimate of the CL21 walk: `qwalk_qualtran.py`
One MNRS walk step of CL21's FindAllSolutions on the Johnson graph J(r, S) is built from Qualtran bloqs:
- a membership probe (`Equals`);
- vertex data-structure accesses (QRAQM: read **and write** of quantum data);
- a QRACM lookup of the new sketch (unit-cost QRAM, QROAM or QROM, from `qsieve.qualtran_oracle`);
- 2·U popcount tests (`HammingWeightCompute` + `LessThanConstant`);
- a pair counter (`Add`) and the check (`LessThanConstant`).

Parameters come from CL21 Thm 4: bucket r = 2^(0.0767d), vertex S = 2^(0.0495d), U = 2 (ρ → 0). The script compares against Grover-in-bucket (Laarhoven, `iteration_cost` from our Grover code) and the classical BDGL count.

```bash
python qwalk_qualtran.py --dims 60 80 100 150 200 300 406   # ~1 min, writes results/qwalk_vs_grover.csv
```

| d | walk, unit QRAQM | walk, circuit QRAQM (swap network) | Grover-in-bucket (QRAM / QROAM) | walk qubits |
|---|---|---|---|---|
| 100 | 2^34.1 Toffoli | 2^41.0 | 2^34.5 / 2^34.9 | 1.7·10⁴ |
| 200 | 2^57.3 | 2^70.0 | 2^61.1 / 2^64.1 | 5.5·10⁵ |
| 406 | 2^104.9 | 2^128.3 | 2^115.8 / 2^124.4 | 6.0·10⁸ |

(Rows use unit-cost QRACM, except the QROAM figure for Grover.)

**Reading.** The walk beats Grover-in-bucket from d ≈ 100 **only if quantum memory can be read and written at unit cost**. With circuit QRAQM it is the most expensive option at every d, and it always needs about 2^(0.0495d) vectors in qubits (6·10⁸ logical qubits at β = 406). This is the quantitative answer to "walks need no QRAM": they need *more* of it, plus writable quantum memory.

The model drops o(d) terms (constants are set to 1). Read the totals as orders of magnitude; the comparison between rows is the result. Classical bucketing work (2^(0.257d) RAM operations in CL21's balance) is not included in the walk totals.

## 2. Exact toy walk: `qwalk_toy.py`
A real bucket of n lattice vectors (q-ary lattice, d = 16) containing M reducing pairs. The MNRS search on J(n, S) is simulated **exactly**:
- the Szegedy operator W = R_B R_A on the edge space;
- the checking oracle;
- the approximate reflection about |π⟩ built from t-bit phase estimation of W (simulated through W's spectral decomposition, ancilla included).

```bash
python qwalk_toy.py --n 8 10 11 --S 3      # ~1 min; results/qwalk_toy.json and qwalk_toy.png
```

| n | vertices | edge space | marked fraction | P(success) after 1 round | walk cost | Grover over pairs |
|---|---|---|---|---|---|---|
| 8 | 56 | 840 | 0.29 | 0.97 | 18 | 5 calls, P = 0.99 |
| 10 | 120 | 2,520 | 0.19 | 0.93 | 18 | 7 calls, P = 0.94 |
| 11 | 165 | 3,960 | 0.16 | 0.87 | 18 | 7 calls, P = 0.99 |

At toy sizes, setup (S) and phase estimation (2(2^t − 1) steps per reflection) make the walk costlier than Grover. Its advantage exists only asymptotically.
