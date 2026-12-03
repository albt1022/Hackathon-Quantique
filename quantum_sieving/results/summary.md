# qsieve-sim — results summary

## Assumptions

```
{
 "phys_err": 0.001,
 "p_threshold": 0.01,
 "cycle_time_us": 1.0,
 "reaction_time_us": 10.0,
 "error_budget": 0.01,
 "routing_overhead": 0.5,
 "classical_popcounts_per_s": 1000000000.0,
 "classical_word_bits": 32
}
```

## 1. Small-scale simulation (instrumented Gauss sieve, identical instances)

- Exact-SVP success rate: classical driver 100%, Grover-BBHT driver 100% (dims 24–52, 4 lattices per dim).

| backend | unit | mean cost at d=52 | fitted log₂ slope (d≥32) | searches with a missed solution |
|---|---|---|---|---|
| classical | ip | 3.22e+08 | 0.446 | 0.0 |
| classical_popcount | pc | 3.48e+08 | 0.442 | 10335.8 |
| grover_knownM | G | 6.27e+06 | 0.345 | 0.0 |
| grover_bbht | G | 2.36e+07 | 0.363 | 13.0 |
| grover_popcount | Gg | 6.11e+06 | 0.327 | 8.8 |

- Query speed-up (classical scan ÷ BBHT Grover) at d=52: ×13.7; at d=24: ×2.9.
- Priced at d=52: classical popcount sieve 2^38.9 RAM ops vs filtered Grover 2^34.8 logical Toffolis with qram.
- Priced at d=52: classical popcount sieve 2^38.9 RAM ops vs filtered Grover 2^35.3 logical Toffolis with qroam.
- Priced at d=52: classical popcount sieve 2^38.9 RAM ops vs filtered Grover 2^36.3 logical Toffolis with qrom.

## 2. G6K baseline (same lattices)

- Success (exact λ₁ found) by G6K sieve: bdgl 88%, bgj1 100%, gauss 97%, nv 100%
- G6K gauss sieve wall time at d=52: 1186 ms (1 thread).

## 3. Qualtran: one Grover iteration (popcount n=255)

| log₂N | model | Toffolis | logical qubits | Toffoli depth |
|---|---|---|---|---|
| 20 | qram | 273 | 540 | 106 |
| 20 | qroam | 3.48e+04 | 1.66e+04 | 3.29e+04 |
| 20 | qrom | 2.1e+06 | 559 | 2.1e+06 |
| 40 | qram | 293 | 560 | 127 |
| 40 | qroam | 3.56e+07 | 1.67e+07 | 3.36e+07 |
| 40 | qrom | 2.2e+12 | 599 | 2.2e+12 |
| 64 | qram | 317 | 584 | 151 |
| 64 | qroam | 1.46e+11 | 6.85e+10 | 1.37e+11 |
| 64 | qrom | 3.69e+19 | 647 | 3.69e+19 |

- Fast costing vs full Qualtran decomposition: max |ΔToffoli| = 0.

## 4. Extrapolation (AllPairs/NV, AGPS20 conventions)

| quantum metric | d range where quantum < classical (grid 50–800) | log₂ advantage at d = 200 / 400 / 600 / 800 |
|---|---|---|
| log2_toffoli_qram | all ≥ 50 | 25.54 / 46.46 / 67.28 / 88.05 |
| log2_toffoli_qroam | all ≥ 50 | 5.02 / 5.05 / 4.96 / 5.4 |
| log2_toffoli_qrom | 50–60 | -14.34 / -35.31 / -56.4 / -76.54 |
| log2_ge19_qram | all ≥ 200 | 0.49 / 19.5 / 39.08 / 58.72 |
| log2_ge19_qroam | never | -42.26 / -65.51 / -88.08 / -109.32 |
| log2_ge19_qrom | never | -43.63 / -66.97 / -89.63 / -110.94 |
| log2_quantum_queries | all ≥ 50 | 23.1 / 44.13 / 65.04 / 85.9 |

## 5. One Grover search, physical (GE19-style volume model)

| log₂N | model | iterations | logical qubits | code distance | physical qubits | quantum time | classical time (1 core) |
|---|---|---|---|---|---|---|---|
| 20 | qram | 512 | 540 | 19 | 1.1e+06 | 1.03 s | 1.05 ms |
| 20 | qroam | 512 | 1.66e+04 | 27 | 3.68e+07 | 7.57 min | 1.05 ms |
| 20 | qrom | 512 | 559 | 29 | 1.89e+06 | 8.65 h | 1.05 ms |
| 30 | qram | 1.64e+04 | 550 | 23 | 1.58e+06 | 43.7 s | 1.07 s |
| 30 | qroam | 1.64e+04 | 5.23e+05 | 37 | 2.15e+09 | 7.36 d | 1.07 s |
| 30 | qrom | 1.64e+04 | 579 | 37 | 3.17e+06 | 41.2 yr | 1.07 s |
| 40 | qram | 5.24e+05 | 560 | 25 | 1.83e+06 | 27.7 min | 18.3 min |
| 40 | qroam | 5.24e+05 | 1.67e+07 | 47 | 1.11e+11 | 26.2 yr | 18.3 min |
| 40 | qrom | 5.24e+05 | 599 | 47 | 5.24e+06 | 1.72e+06 yr | 18.3 min |
| 50 | qram | 1.68e+07 | 570 | 29 | 2.49e+06 | 18.5 h | 13 d |
| 50 | qroam | 1.68e+07 | 5.35e+08 | 55 | 4.85e+12 | 3.14e+04 yr | 13 d |
| 50 | qrom | 1.68e+07 | 619 | 57 | 7.9e+06 | 6.82e+10 yr | 13 d |
| 60 | qram | 5.37e+08 | 580 | 33 | 3.15e+06 | 30.1 d | 36.6 yr |
| 60 | qroam | 5.37e+08 | 1.71e+10 | 65 | 2.17e+14 | 3.8e+07 yr | 36.6 yr |
| 60 | qrom | 5.37e+08 | 639 | 65 | 1.05e+07 | 2.55e+15 yr | 36.6 yr |
