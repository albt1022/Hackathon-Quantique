# Quantum sieving

> Folder `quantum_sieving/` of the team archive (formerly `qsieve-sim`). The shared library
> `qsieve/` and the full pipeline `experiments/run_all.py` are unchanged; each sub-folder
> has a focused entry point, a README and the results it produced.

| Sub-folder | What | Entry point |
|---|---|---|
| `grover_2sieve/` | Grover-accelerated pair sieve (Gauss sieve, BBHT / known-M Grover vs classical scan), G6K baseline results | `run_grover_2sieve.py` |
| `filtered_grover/` | AGPS20 filtered quantum search (popcount filter + amplitude amplification) vs G6K-style filtered scan | `run_filtered_grover.py` |
| `tuple3_sieve/` | 3-tuple sieve vs 2-sieve on identical lattices: list size, classical calls, Grover and nested-AA calls | `tuple3.py`, `plot_tuple3.py` |
| `qualtran_estimations/` | Qualtran Grover iteration (QRAM / QROAM / QROM), surface-code and Felis cat-qubit costing | `run_qualtran.py`, `felis_grover_cost.py` |

Shared code: `qsieve/` (lattice, geometry, search backends, sieve, Qualtran oracle, physical
model, asymptotics, G6K wrapper). Tests: `python -m pytest -q tests/` (11 tests).

# qsieve-sim: classical vs Grover pair-reduction in lattice sieving

Sorbonne QI team · Quantum Defense Hackathon 2026

A reproducible Python simulator. It answers one question: **if the pair-reduction
search inside a lattice sieve is replaced by Grover search, what do we gain, and
what does it actually cost on a fault-tolerant quantum computer?**

The pipeline runs in four layers. Each layer feeds the next.

| Layer | What it does | Module |
|---|---|---|
| 1. Exact small-scale simulation | Instrumented Gauss sieve on q-ary lattices (d = 24–52), success = exact SVP. Every search is evaluated by 5 strategies on the *identical* instance. | `sieve.py`, `search.py`, `lattice.py` |
| 2. Classical baseline | G6K (gauss / nv / bgj1 / bdgl) on the same lattices | `g6k_baseline.py` |
| 3. Gate-level cost | Qualtran bloqs for one Grover iteration: data loading (3 QRAM models) + XOR-popcount + comparator + diffusion | `qualtran_oracle.py` |
| 4. Extrapolation | AllPairs/NV cost to d = 800 (AGPS20 conventions), surface-code physical estimates, crossovers | `asymptotics.py`, `physical.py`, `geometry.py` |

## What "quantum sieving" means operationally here

A sieve repeatedly asks: *given a vector v and the list L, find w ∈ L with
‖v ± w‖ < ‖v‖* (or find all w that v reduces). That predicate is the Grover oracle.
Everything else (sampling, list updates, sorting) stays classical. This follows the
model in which the quantum exponents in the literature are derived.

- **Classical**: random-order scan. Cost is counted in inner products, or in
  popcounts + inner products with the G6K-style SimHash filter.
- **Grover (known M)**: ideal, j = ⌊π/4θ⌋ iterations.
  **Grover BBHT**: realistic, number of solutions unknown [BBHT98 Thm 3], with a
  budget of 4.5√N, after which the search reports "none". Misses are recorded.
  **Filtered Grover**: AGPS20 Algorithm 2, i.e. Grover on the popcount filter nested
  inside amplitude amplification on the exact test.
- The quantum backends sample the **exact** measurement distribution: with M marked
  items out of N, after j iterations the probability of success is sin²((2j+1)θ).
  This matches a brute-force statevector to 10⁻¹² (see `tests/`). The simulation is
  therefore exact for Grover, not an approximation, and it scales to sieve-sized lists.
- The driving backend sets the sieve trajectory. The other backends are costed on the
  same instance ("shadow" costs), so the comparison uses the same inputs and the same
  success metric.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests/                      # 11 tests, ~20 s
python experiments/run_all.py --quick           # ~2 min
python experiments/run_all.py                   # full: d=24..52, 4 lattices/dim, ~25 min on 2 cores
```
Outputs go to `results/*.csv` and `results/summary.md`, plus `figures/fig1..fig7.png`.
Every random choice is seeded.

**G6K install** (optional): `pip install cython cysignals fpylll`, then
`pip install --no-build-isolation g6k`. If the linker can't find `-lgmp`, install
`libgmp-dev`, or symlink `libgmp.so.10` → `libgmp.so` and set `LIBRARY_PATH`.

## Headline results (full run, see `results/summary.md`)

**1. Small scale (d = 24–52, 32 lattices, both drivers: 100 % exact-SVP success)**
- Queries per SVP solve grow as 2^0.446d (classical scan) vs 2^0.363d (Grover BBHT),
  2^0.345d (Grover, M known) and 2^0.327d (filtered Grover).
- Query speed-up is ×2.9 at d = 24 and ×13.7 at d = 52.
- The slope ratio is not ½ because the *number* of searches is not reduced. Only
  each search is accelerated.
- BBHT pays ≈ 4× the ideal known-M cost. It also misses a solution in ~13 searches
  per run, which never prevented SVP success.

**2. Qualtran: cost of one Grover iteration (popcount, n = 255)**

| list size N | unit-cost QRAM | QROAM (circuit) | QROM (circuit) |
|---|---|---|---|
| 2^20 | 273 Toffoli, 540 qubits | 3.5·10⁴ Toffoli, 1.7·10⁴ qubits | 2.1·10⁶ Toffoli |
| 2^40 | 293 Toffoli | 3.6·10⁷ Toffoli, 1.7·10⁷ qubits | 2.2·10¹² Toffoli |

- The popcount core costs ≈ n Toffolis, fewer than AGPS20's 3n−5, thanks to Gidney's
  measurement-based uncomputation.
- **Data loading dominates everything** unless QRAM is assumed to be free.

**3. Extrapolation to cryptographic dimensions (AllPairs/NV)**

| quantum cost model | quantum cheaper than classical for | advantage at d = 400 / 800 |
|---|---|---|
| queries only | all d | 2^44 / 2^86 |
| logical Toffoli, unit-cost QRAM | all d ≥ 50 | 2^46 / 2^88 |
| logical Toffoli, QROAM | all d, but **constant** factor | 2^5 / 2^5 |
| physical spacetime volume, unit-cost QRAM | d ≳ 200 | 2^19.5 / 2^59 |
| physical spacetime volume, QROAM (QROM similar) | **never** | 2^−65.5 / 2^−109 |

**4. One Grover search on a surface code** (p = 10⁻³, 1 µs cycle, 10 µs reaction)
- With N = 2^50 and unit-cost QRAM: ~2.5 M physical qubits and 18.5 h, versus 13 days
  on one classical core.
- The same search with QROAM: 4.9·10¹² physical qubits and 3·10⁴ years.

**Take-away.** The Grover speed-up of sieving is real in query complexity. It
survives error correction **only if QRAM is a cheap, passive device**. With
circuit-model QRAM, each lookup costs Ω(N) spacetime volume, which cancels the √N
gain: the asymptotic advantage vanishes (QROAM) or reverses (QROM). This matches
AGPS20 §7.1 and the QRAM caveats of CL21 and EKdW25. Our simulator makes it
quantitative and reproducible.

## Assumptions and limitations (say these out loud in the pitch)

- **Gauss sieve, not G6K's bgj1/BDGL.** Our instrumented sieve is a Gauss sieve. The
  extrapolation uses the AllPairs (NV) structure, the simplest one to cost. Bucketed
  sieves make each search smaller, which shrinks the quantum gain further. AGPS20 find a GE19 crossover at d = 312 for
  ListDecoding.
- **QRAM model.** "Unit-cost QRAM" ignores the cost of the N-router device. It is the
  model in which 0.2653, 0.2570 and 0.2846 are stated. QROAM is costed with Qualtran's
  Toffoli-optimal block size; a qubit-constrained block size trades Toffolis for qubits.
- **Physical model.** The GE19-style volume model uses p_L = 0.1(p/p_th)^((δ+1)/2), up
  to 1000 CCZ factories and a reaction-limited depth. It is cross-checked against
  Qualtran's single-factory Gidney–Fowler model (`qualtran_*` columns), which is ≈15–20×
  slower because its Toffolis are serial.
- **Classical time** assumes 10⁹ popcounts/s/core, an order of magnitude only. Classical
  search parallelises perfectly; Grover does not (depth √(N/P) on P machines).
- **Inner-product oracle** (`InnerProductOracle`) is costed at call-graph level
  (shift-and-add with 16-bit coordinates). It is not decomposed to gates.
- **Popcount threshold convention.** AGPS20's `pf(d,n,k)` counts wt ≤ k−1; ours counts
  wt ≤ k. Their doctest values are reproduced exactly with k−1 (tested).
- **Not modelled here**: dimensions-for-free / progressive sieving, the cost of the outer
  BKZ loop. 3-tuple sieving is simulated in `tuple3_sieve/`, quantum random walks (CL21)
  in `../quantum_walks/`.

## Files

```
qsieve/            library (geometry, lattice, search, sieve, qualtran_oracle, physical, asymptotics, g6k_baseline)
experiments/       run_all.py (pipeline), figures.py, summary.py
tests/test_core.py exactness of Grover simulation, AGPS20 doctests, Qualtran fast-vs-decomposed, sieve end-to-end
results/           CSVs, crossovers.json, assumptions.json, summary.md
figures/           fig1 queries vs d · fig2 per-search √ scaling · fig3 priced small dims · fig4 Qualtran per iteration
                   fig5 crypto crossover · fig6 literature exponents · fig7 G6K baseline
```

## References
- [AGPS20] Albrecht, Gheorghiu, Postlethwaite, Schanck. *Estimating quantum speedups for lattice sieves.* ASIACRYPT 2020, ePrint 2019/1161.
- [G6K] Albrecht, Ducas, Herold, Kirshanova, Postlethwaite, Stevens. *The General Sieve Kernel and New Records in Lattice Reduction.* EUROCRYPT 2019, ePrint 2019/089.
- [CL21] Chailloux, Loyer. *Lattice Sieving via Quantum Random Walks.* ASIACRYPT 2021, ePrint 2021/570.
- [EKdW25] Engelberts, Chen, Gilani, van Hoof, Jeffery, de Wolf. *An Improved Quantum Algorithm for 3-Tuple Lattice Sieving.* CRYPTO 2026, ePrint 2025/2189.
- [BBHT98] Boyer, Brassard, Høyer, Tapp. *Tight bounds on quantum searching.* Fortschr. Phys. 1998.
- Qualtran (Google Quantum AI), v0.7.0; Gidney–Fowler CCZ factories; Gidney–Ekerå 2019 surface-code conventions.
