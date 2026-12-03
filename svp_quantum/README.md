# SVP solving with quantum speed-ups: unstructured Grover search on Alice & Bob Felis

> Folder `svp_quantum/` of the team archive. The structured counterpart (quantum enumeration,
> "Part 2" below) now lives in `../quantum_enumeration/` and imports the shared
> `svp_grover/` package from here.

Sorbonne QI, Quantum Defense Hackathon, 2026-12-02.

## Question
Forget sieving. Treat exact SVP as **unstructured search** and ask: at which lattice
dimension does Grover search on cat-qubit hardware (Felis model) beat a classical computer?

## What the program does
1. **Instance** (`svp_grover/lattice.py`). A random q-ary lattice (fpylll, k = n/2, q of about 2^10),
   BKZ-20 reduced. λ₁ and the number M of shortest vectors are computed exactly by enumeration
   for n ≤ 50; above that, λ₁ is taken from the Gaussian heuristic.
2. **Search space**. A *rigorous* coefficient box |x_i| ≤ R·‖B⁻¹[:,i]‖ that provably contains
   every lattice vector of norm ≤ R. Both sides search this same box with the same predicate,
   0 < ‖xB‖² ≤ R².
3. **Classical**
   - `bruteforce.c`: Gray-code scan of the box. Each step costs n adds to update v, then n
     multiply-adds for the norm. Throughput is measured; full scans for small n are
     cross-checked against M.
   - fpylll Schnorr–Euchner enumeration (no pruning), timed from the same reduced basis.
     This is the realistic classical exact-SVP solver at these sizes.
4. **Quantum oracle** (`svp_grover/oracle.py`). A reversible circuit that uses only Felis
   native gates (X, H, CX, CCX):
   v = Σ x_i b_i (NAF constant multiplications with Cuccaro adders/subtractors) → |v_j| →
   squares in parallel → adder tree → carry-chain comparison with R²+1, AND x ≠ 0 →
   phase → uncompute. A single generator feeds three sinks:
   - Qiskit circuit, for the Felis emulator;
   - exact gate counter with an ASAP schedule (1 native gate = 1 Felis cycle);
   - bit-level classical simulator that checks the oracle on basis states. Result: 0
     mismatches, and all ancillas are restored.
5. **Felis** (`svp_grover/felis.py`). Uses Alice & Bob's own logical cat-qubit model, imported
   from `qiskit-alice-bob-provider` (`processor/logical_cat.py`, Gouzien et al. 2023):
   τ = 5d/κ₂ per gate, with p_X and p_Z per qubit per cycle. The provider has no standalone
   resource-estimator API, so this model plus our exact cycle count *is* the estimator.
   The code is re-tuned per size (smallest odd d, then smallest n̄) so that
   Q·cycles·p ≤ 1 % per search. Presets: EARLY, TARGET, and a ×10 what-if.
   Physical cats = Q(2d−1)·1.5.
6. **Emulator** (`emulate_toy.py`). Builds the full Grover circuit for a toy lattice,
   transpiles and schedules it on `EMU:*:LOGICAL_*` backends, and simulates it with Aer MPS.
   The MPS simulation is exact here, because only the m search qubits are ever in
   superposition. Every measured x is then checked.

## Part 2: quantum enumeration (structured counterpart)
`../quantum_enumeration/run_qenum.py` + `qenum.py` + `enum_tree.c` (moved)
- **Algorithm.** Montanaro's quantum backtracking applied to Schnorr–Euchner enumeration,
  as proposed by Aono–Nguyen–Shen (ASIACRYPT 2018). The radius is fixed at R = λ₁ and there
  is no pruning.
- **Tree.** A *padded* enumeration tree. Every alive node at level k gets 2^{b_{k-1}} child
  slots, where x_{k-1} = round(centre) + δ. Children outside the bound are leaves rejected by
  the predicate, so no per-child predicate calls are needed. Its size is
  T_q = 1 + Σ_k N_k·2^{b_{k-1}}.
  - N_k is counted exactly with a C enumerator for n ≤ 48.
  - For n > 48, N_k comes from the Gaussian-heuristic profile of the actual BKZ-20 basis,
    times a factor calibrated on the exact counts (about ×1.7).
- **Walk step.** R_B R_A, each reflection built from:
  - a thermometer level encoding;
  - anchor logic;
  - a fixed-point Gram–Schmidt predicate: NAF MACs with round(2^f μ), masked squares,
    a ×round(2^g r_j/R²) weighting, an adder tree and a carry-chain comparator;
  - child centres copied out of z_j;
  - Montanaro diffusion: controlled R_y synthesised as 200 Clifford+T gates, controlled-H,
    and a multi-controlled Z;
  - uncompute.
  The predicate and the centres are verified against float GSO on basis states, with 0
  mismatches outside the slack band and all ancillas restored. The diffusion is counted, not
  simulated.
- **Walk-step count.**
  - Optimistic: 32·√(T_q n)·log₂n. The 32·√(Tn) factor is the controlled-U bound of Bai
    et al. 2023, with K = 1 and Montanaro's path sampling.
  - Conservative: 32·√(T_q n)·79·n, i.e. K = 79 repetitions as in Bai et al., times n
    descent rounds.
- **Same Felis model and 1 % budget** as Part 1. Classical enumeration is measured with
  fpylll for n ≤ 48, and costed as T_alive × measured ns per node beyond.

## Run
```bash
pip install qiskit-alice-bob-provider fpylll cysignals pandas matplotlib
python run_experiment.py                       # ~15 min on 2 cores, writes results/
python run_experiment.py --analyse-only        # re-plot / re-fit from the CSV
python emulate_toy.py                          # toy Grover on Felis NOISELESS + TARGET
python emulate_toy.py --basis "[[-2,-3],[-3,2]]" --backends EMU:15Q:LOGICAL_EARLY --shots 50
```
Useful flags: `--dims`, `--seeds`, `--q-bits`, `--budget`, `--c-dh` (Dürr–Høyer constant),
`--cores` (parallel classical baseline), `--count-max-n`.

## Outputs (`results/`)
- `results_per_instance.csv`: everything, per (n, seed).
- `summary_median_by_n.csv`: medians per n. Time columns are log2 seconds.
- `crossover.json`: crossover dimensions, runtime at the crossover, and fitted classical models.
- `svp_time_vs_dim_threshold.png`, `svp_time_vs_dim_minfind.png`.
- `emulator_toy*.json`: Felis emulator runs.

## Two modes
- **threshold**: the radius R = λ₁ is known, and the box is built for λ₁. Grover needs
  π/4·√(2^m/M) iterations, against (N+1)/(M+1) expected classical candidates. This is the
  mode most favourable to Grover.
- **minfind**: SVP from scratch. The box is built for ‖b₁‖. Dürr–Høyer needs 22.5·√(2^m)
  iterations (their bound), against a full classical scan.

## Caveats
- Grover is costed with the padded register 2^m (m = Σ⌈log₂(2c_i+1)⌉), which is its real
  search space.
- The enumeration time is extrapolated beyond n = 48 by a fit a·n·log₂n + b·n + c. The
  preprocessing is weak (BKZ-20). Stronger preprocessing or pruning would only make
  enumeration faster.
- Felis model: CCX is native and costs one cycle (no magic-state factory). Routing is a flat
  +50 %. Decoding and reaction time are ignored. Any n̄ > 19 (the TARGET preset value) is an
  extrapolation. All of these favour the quantum side.
- The oracle is not optimised to the limit; Gidney adders, windowed arithmetic, etc. could
  cut it further. The oracle-free lower bound (1 cycle per Grover iteration) shows how much
  could possibly be gained.
