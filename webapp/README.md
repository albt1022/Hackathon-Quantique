# Demo: Quantum Lattice Attack Estimator

An interactive single-page tool for the jury. You choose:
- an algorithm: Grover NV 2-sieve, Grover 2-sieve with LSF buckets, quantum-walk 2-sieve, quantum 3-tuple sieve, or quantum enumeration;
- a target β (ML-KEM-512/768/1024 core-SVP, SVP-180, our d = 52);
- a QRAM model, an error-correction scheme (surface code, cat qubits with the Felis model, A&B 2030 spec, ideal), and the hidden constant;
- a hardware roadmap (Alice & Bob, PROQCIMA, Pasqal, Quandela, Quobly, IBM), the fleet size, the deadline and the classical opponent.

It shows:
- logical and physical qubits, code distance, and the runtime of one instance;
- the instances needed for the deadline;
- the earliest feasible year (optimistic / realistic / pessimistic), per roadmap;
- a benchmark matrix of algorithm × memory model;
- oracle calls, quantum vs classical;
- a wartime preset.

Published version: https://claude.ai/artifact/1JBk7tMGgZ2G2hRXVHPcVY (private until shared).

| File | Role |
|---|---|
| `page.html` | page source (UI, charts) with a `/*MODEL*/` placeholder |
| `model.js` | the cost and date model, pure functions, also runs in Node |
| `build.py` | injects `model.js` into `page.html` → `index.html` |
| `index.html` | the built, self-contained page (open it in any browser, offline) |
| `check_model.js` | cross-checks against our Felis, GE19 and quantum-enumeration results (`node check_model.js`) |
| `check_render.py` | headless render at laptop and phone widths, reports JS errors (`pip install playwright && playwright install chromium`) |

Calibration from our runs:
- Qualtran iteration costs and QROAM scaling;
- the hidden constant 2^6.6 (d ≤ 52 runs);
- quantum-enumeration step cost;
- the Felis cat-qubit formulas.

Roadmap figures and the assumed clocks are listed on the page.
