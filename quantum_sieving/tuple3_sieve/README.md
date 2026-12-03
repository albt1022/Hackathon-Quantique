# 3-tuple sieve vs 2-sieve

New on 3 Dec 2026, following the mentor's suggestion to compare 3-tuple and pair sieving.

`tuple3.py` runs two "keep the N shortest" k-list sieves on the **same** q-ary lattices with the
same sampler, until a shortest vector (exact λ₁ from enumeration) is in the list:

| | solutions | list size |
|---|---|---|
| 2-sieve | pairs with ‖x ∓ y‖ < max(‖x‖, ‖y‖) | 3.2·2^(0.2075d) |
| 3-sieve | triples with ‖x ± y ± z‖ < max(‖x‖, ‖y‖, ‖z‖), (x, y) passing \|cos\| ≥ 1/3 | 3.2·2^(0.1887d) |

For every query vector x, each round counts:
- **classical calls**: inner products. 2-sieve: scan y. 3-sieve: scan y, then scan z for each filtered y (Herold–Kirshanova style).
- **quantum calls (Grover)**: find-all Grover over y (2-sieve) or over all pairs (y, z) (3-sieve).
- **quantum calls (nested AA)**: outer amplitude amplification over y ("has a completing z"), inner Grover over z, in the spirit of Engelberts et al. 2025.

Quantum counts are expected iteration numbers from the exact law sin²((2j+1)θ), the same convention as `qsieve.search`.

## Run
```bash
python tuple3.py --dims 20 24 28 32 36 40 44 48 --seeds 3   # ~3 min
python plot_tuple3.py                                       # results/tuple3_vs_pair.png
```

## Results (d = 20–48, 3 lattices per d, 100 % exact-SVP success for both)

| sieve | list at d = 48 | classical calls at d = 48 | Grover calls | nested-AA calls | fitted slopes (classical / Grover / nested) |
|---|---|---|---|---|---|
| 2-sieve | 3,188 | 8.6·10⁷ | 5.3·10⁶ | — | 2^0.459d / 2^0.354d / — |
| 3-sieve | 1,706 | 1.5·10⁹ | 1.8·10⁸ | 8.7·10⁷ | 2^0.489d / 2^0.402d / 2^0.391d |

Reading:
- The 3-sieve needs **47 % less memory** at d = 48, but about 17× more classical calls.
- Grover narrows that gap less than the nested AA does. Nested amplitude amplification halves the 3-sieve's quantum calls, but they stay about 16× above the quantum 2-sieve at d = 48.
- This matches the literature: the quantum 3-sieve (2^0.2846d, Engelberts et al.) beats the *classical* 2-sieve (2^0.2925d) but not the quantum 2-sieve (2^0.2563d). Its selling point is memory and 2^o(d) qubits (no QQRAM).
- At these dimensions lower-order terms dominate, so the fitted slopes are not the asymptotic exponents.

Files: `results/tuple3_vs_pair_runs.csv` (per run), `results/tuple3_summary.md`, `results/tuple3_vs_pair.png`.
