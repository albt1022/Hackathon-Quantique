#!/usr/bin/env python3
"""One-stop reproducible pipeline.

    python experiments/run_all.py                 # everything (≈ 25 min on 2 cores)
    python experiments/run_all.py --quick         # small dims, 2 seeds (≈ 2 min)
    python experiments/run_all.py --stages sieve,figures

Stages
  sieve     instrumented Gauss sieve, classical vs Grover drivers, identical instances
  g6k       G6K baseline on the same instances
  qualtran  Qualtran costs of one Grover iteration (3 QRAM models) + inner-product oracle
  crypto    AllPairs/NV extrapolation to cryptographic dimensions + physical estimates
  figures   plots into figures/
  summary   results/summary.md
All randomness is seeded; outputs go to results/ and figures/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

SIMHASH_BITS = 128
CL_BACKENDS = ("classical", "classical_popcount")
Q_BACKENDS = ("grover_knownM", "grover_bbht", "grover_popcount")


# ------------------------------------------------------------------------------ pricing
_tof_cache = {}


def _price_quantum(N: int, d: int, kind: str, model: str) -> float:
    """Toffolis of one iteration of the (popcount | inner-product) oracle on a list of size N."""
    from qsieve.qualtran_oracle import iteration_cost, InnerProductOracle, gate_summary, Diffusion
    m = max(1, math.ceil(math.log2(max(N, 2))))
    key = (m, d, kind, model)
    if key not in _tof_cache:
        if kind == "pc":
            _tof_cache[key] = iteration_cost(2 ** m, SIMHASH_BITS, int(round(0.34 * SIMHASH_BITS)), model)["toffoli"]
        else:
            ip = gate_summary(InnerProductOracle(2 ** m, d, model=model))["toffoli_eq"]
            _tof_cache[key] = ip + gate_summary(Diffusion(2 ** m))["toffoli_eq"]
    return _tof_cache[key]


def price_run(search_log, d: int) -> dict:
    """Price one sieve run search by search.
    classical: RAM instructions (AGPS20 §4): popcount 6n-4l-5, inner product 32^2 d
    quantum  : logical Toffolis per QRAM model (+ classical verification in RAM ops)."""
    from qsieve.physical import classical_popcount_ops, classical_inner_product_ops
    c_pc, c_ip = classical_popcount_ops(SIMHASH_BITS), classical_inner_product_ops(d)
    out = {}
    for rec in search_log:
        N = rec["N"]
        for b in CL_BACKENDS:
            c = rec.get(b)
            if c is None:
                continue
            out.setdefault(f"{b}|ram", 0.0)
            out[f"{b}|ram"] += c["ip"] * c_ip + c["pc"] * c_pc
        for b in Q_BACKENDS:
            c = rec.get(b)
            if c is None:
                continue
            for model in ("qram", "qroam", "qrom"):
                t = c["G"] * _price_quantum(N, d, "ip", model) + c["Gg"] * _price_quantum(N, d, "pc", model) \
                    + c["Rfg"] * _price_quantum(N, d, "ip", model)
                out.setdefault(f"{b}|toffoli_{model}", 0.0)
                out[f"{b}|toffoli_{model}"] += t
            out.setdefault(f"{b}|verify_ram", 0.0)
            out[f"{b}|verify_ram"] += c["ip"] * c_ip
    return out


# ------------------------------------------------------------------------------ stage: sieve
def _one_sieve(args):
    d, seed, driver = args
    from qsieve.lattice import qary_instance
    from qsieve.sieve import GaussSieve
    inst = qary_instance(d, seed=seed)
    r = GaussSieve(inst, driver=driver, seed=seed, simhash_bits=SIMHASH_BITS, log_searches=True).run()
    priced = price_run(r.search_log, d)
    rows = []
    for b, c in r.costs.items():
        rows.append(dict(d=d, seed=seed, driver=driver, backend=b, success=int(r.success),
                         list_max=r.list_size_max, samples=r.samples, collisions=r.collisions,
                         n_reduce_v=r.n_searches.get("reduce_v", 0), n_reduce_L=r.n_searches.get("reduce_L", 0),
                         ip=c["ip"], pc=c["pc"], G=c["G"], Gg=c["Gg"], Rfg=c["Rfg"],
                         false_negatives=r.false_negatives.get(b, 0), wall_time=r.wall_time,
                         lambda1_sq=r.lambda1_sq, shortest_sq=r.shortest_sq,
                         **{k.split("|")[1]: v for k, v in priced.items() if k.split("|")[0] == b}))
    search_rows = []
    if d == 44 and seed == 0 and driver == "classical":
        for rec in r.search_log:
            row = dict(kind=rec["kind"], N=rec["N"], M=rec["M"], G=rec["G"], FG=rec["FG"])
            for b in CL_BACKENDS + Q_BACKENDS:
                if b in rec:
                    for f, v in rec[b].items():
                        row[f"{b}.{f}"] = v
            search_rows.append(row)
    return rows, search_rows


def stage_sieve(dims, seeds, procs):
    jobs = [(d, s, drv) for d in dims for s in seeds for drv in ("classical", "grover_bbht")]
    jobs.sort(key=lambda x: -x[0])
    rows, srows = [], []
    t = time.time()
    with Pool(procs) as pool:
        for r, s in pool.imap_unordered(_one_sieve, jobs):
            rows += r
            srows += s
            print(f"  sieve d={r[0]['d']} seed={r[0]['seed']} driver={r[0]['driver']} "
                  f"success={r[0]['success']} ({time.time() - t:.0f}s)", flush=True)
    _write_csv(os.path.join(RES, "sieve_runs.csv"), rows)
    if srows:
        _write_csv(os.path.join(RES, "search_log_d44.csv"), srows)


# ------------------------------------------------------------------------------ stage: g6k
def stage_g6k(dims, seeds):
    from qsieve.g6k_baseline import run_g6k, HAVE_G6K
    from qsieve.lattice import qary_instance
    if not HAVE_G6K:
        print("  G6K not available: skipping")
        return
    rows = []
    for d in dims:
        for s in seeds:
            inst = qary_instance(d, seed=s)
            for alg in (("gauss", "nv", "bgj1", "bdgl") if d >= 40 else ("gauss",)):
                try:
                    rows.append(run_g6k(inst, alg=alg, seed=s))
                except Exception as e:  # bdgl needs d large enough on some builds
                    rows.append(dict(d=d, seed=s, alg=alg, wall_time=float("nan"), db_size=0,
                                     best_sq=float("nan"), lambda1_sq=inst.lambda1_sq, success=0, error=str(e)[:80]))
        print(f"  g6k d={d} done", flush=True)
    _write_csv(os.path.join(RES, "g6k_runs.csv"), rows)


# ------------------------------------------------------------------------------ stage: qualtran
def stage_qualtran():
    from qsieve.qualtran_oracle import (iteration_cost, grover_iteration_summary, InnerProductOracle,
                                        gate_summary, LOOKUP_MODELS)
    rows = []
    for n in (127, 255, 511):
        for m in list(range(4, 33, 2)) + [40, 48, 56, 64, 80, 96, 112, 128]:
            for model in LOOKUP_MODELS:
                c = iteration_cost(2 ** m, n, int(n / 3), model)
                rows.append(dict(oracle="popcount", n=n, log2N=m, model=model, toffoli=c["toffoli"],
                                 core_toffoli=c["core_toffoli"], lookup_toffoli=c["lookup_toffoli"],
                                 qubits=c["qubits"], toffoli_depth=c["toffoli_depth"], qroam_lambda=c["lam"]))
    for d in (40, 64, 128, 256, 512):
        for m in (10, 20, 30, 40):
            for model in LOOKUP_MODELS:
                s = gate_summary(InnerProductOracle(2 ** m, d, model=model))
                rows.append(dict(oracle="inner_product", n=d, log2N=m, model=model, toffoli=s["toffoli_eq"],
                                 core_toffoli=float("nan"), lookup_toffoli=float("nan"), qubits=s["qubits"],
                                 toffoli_depth=float("nan"), qroam_lambda=float("nan")))
    _write_csv(os.path.join(RES, "qualtran_iteration.csv"), rows)
    # full-decomposition validation (exact gate counts of the composite bloq)
    val = []
    for m in (8, 12, 16):
        for model in LOOKUP_MODELS:
            s = grover_iteration_summary(2 ** m, 255, 85, model)
            f = iteration_cost(2 ** m, 255, 85, model)
            val.append(dict(log2N=m, model=model, decomposed_toffoli=s["toffoli_eq"], fast_toffoli=f["toffoli"],
                            decomposed_qubits=s["qubits"], fast_qubits=f["qubits"],
                            and_gates=s["and_bloq"], t_gates=s["t"], cswap=s["cswap"], clifford=s["clifford"]))
    _write_csv(os.path.join(RES, "qualtran_validation.csv"), val)
    # AGPS20 popcount circuit for comparison: Toffoli 3n-5 (their App. B) vs ours
    print("  popcount n=255: AGPS20 Toffoli 3n-5 =", 3 * 255 - 5,
          " | Qualtran core (QRAM model, N=2^20) =", iteration_cost(2 ** 20, 255, 85, "qram")["core_toffoli"])


# ------------------------------------------------------------------------------ stage: crypto
def stage_crypto():
    from qsieve.asymptotics import nv_cost_curves, EXPONENTS
    from qsieve.physical import (DEFAULT, grover_search_resources, classical_search_resources,
                                 qualtran_physical)
    from qsieve.qualtran_oracle import iteration_cost
    from qsieve.geometry import popcount_rates
    rows = [nv_cost_curves(d) for d in range(50, 801, 10)]
    _write_csv(os.path.join(RES, "nv_crypto.csv"), rows)
    cross = {}
    for key in ("log2_toffoli_qram", "log2_toffoli_qroam", "log2_toffoli_qrom",
                "log2_ge19_qram", "log2_ge19_qroam", "log2_ge19_qrom", "log2_quantum_queries"):
        ref = "log2_classical_queries" if key == "log2_quantum_queries" else "log2_classical"
        wins = [r["d"] for r in rows if r[key] < r[ref]]
        dstar = wins[0] if wins else None
        adv = {r["d"]: round(r[ref] - r[key], 2) for r in rows if r["d"] in (200, 300, 400, 500, 600, 800)}
        cross[key] = dict(crossover_d=dstar, quantum_wins_range=[min(wins), max(wins)] if wins else None,
                          grid=[rows[0]["d"], rows[-1]["d"]], log2_advantage=adv)
    json.dump(cross, open(os.path.join(RES, "crossovers.json"), "w"), indent=2)
    _write_csv(os.path.join(RES, "exponents.csv"), [e.__dict__ for e in EXPONENTS])
    # single search, side by side, at selected list sizes
    srows = []
    n, d_ref = 255, 256
    pr = popcount_rates(d_ref, n, 85)
    for m in (20, 30, 40, 50, 60):
        N = 2 ** m
        cl = classical_search_resources(N, n, d_ref, pr["pass_rate"])
        for model in ("qram", "qroam", "qrom"):
            it = iteration_cost(N, n, 85, model)
            q = grover_search_resources(N, n, it)
            row = dict(log2N=m, model=model, iterations=q["iterations"], toffoli=q["toffoli"],
                       toffoli_depth=q["toffoli_depth"], logical_qubits=q["logical_qubits"],
                       code_distance=q["code_distance"], factories=q["factories"],
                       physical_qubits=q["physical_qubits"], quantum_seconds=q["seconds"],
                       classical_ram_ops=cl["ram_ops"], classical_seconds_1core=cl["seconds_one_core"])
            if q["toffoli"] < 1e15 and it["qubits"] < 1e8:
                try:
                    qp = qualtran_physical(q["toffoli"], it["qubits"])
                    row.update(qualtran_phys_qubits=qp["physical_qubits"], qualtran_seconds=qp["seconds"],
                               qualtran_failure=qp["failure_prob"], qualtran_data_d=qp["data_d"])
                except Exception as e:
                    row.update(qualtran_error=str(e)[:80])
            srows.append(row)
    _write_csv(os.path.join(RES, "single_search_physical.csv"), srows)
    json.dump(DEFAULT.as_dict(), open(os.path.join(RES, "assumptions.json"), "w"), indent=2)


# ------------------------------------------------------------------------------ helpers
def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {os.path.relpath(path, ROOT)} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default="sieve,g6k,qualtran,crypto,figures,summary")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2)))
    a = ap.parse_args()
    dims = list(range(24, 41, 4)) if a.quick else list(range(24, 53, 4))
    seeds = [0, 1] if a.quick else [0, 1, 2, 3]
    stages = a.stages.split(",")
    for st in stages:
        t = time.time()
        print(f"[{st}]", flush=True)
        if st == "sieve":
            stage_sieve(dims, seeds, a.procs)
        elif st == "g6k":
            stage_g6k(dims, seeds)
        elif st == "qualtran":
            stage_qualtran()
        elif st == "crypto":
            stage_crypto()
        elif st == "figures":
            from experiments.figures import make_all
            make_all(RES, FIG)
        elif st == "summary":
            from experiments.summary import write_summary
            write_summary(RES, os.path.join(RES, "summary.md"))
        print(f"[{st}] {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
