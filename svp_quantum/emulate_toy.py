#!/usr/bin/env python3
"""End-to-end Grover-for-SVP on Alice & Bob's Felis local emulator.

Builds the full circuit (H^m, k x [arithmetic oracle + diffusion], measure)
for a toy lattice, transpiles + schedules it with a Felis logical backend,
simulates it (Aer MPS: exact here, since only the m search qubits are ever in
superposition) and checks every measured x classically.

Also cross-checks our ASAP cycle count against the Felis scheduler duration,
which is what the full-size estimates in run_experiment.py rely on.

Examples
  python emulate_toy.py                                   # NOISELESS + TARGET
  python emulate_toy.py --backends EMU:15Q:LOGICAL_EARLY --shots 50
  python emulate_toy.py --basis "[[3,1],[1,-3]]"           # your own lattice
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svp_grover.lattice import make_instance, toy_instance                  # noqa: E402
from svp_grover.oracle import (CountSink, build_grover_circuit, decode,       # noqa: E402
                               grover_iterations, plan_layout, verify_oracle)
from svp_grover.felis import PRESETS, cycle_time, p_cycle, run_on_felis       # noqa: E402

PRESET_OF = {"EMU:40Q:LOGICAL_TARGET": "TARGET", "EMU:15Q:LOGICAL_EARLY": "EARLY"}


def asap_cycles(qc) -> int:
    cs = CountSink()
    for ins in qc.data:
        nm = ins.operation.name
        if nm in ("measure", "barrier"):
            continue
        getattr(cs, nm)(*[qc.find_bit(q).index for q in ins.qubits])
    return cs.depth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--q-bits", type=int, default=4)
    ap.add_argument("--basis", type=str, default=None, help="JSON integer basis (rows), overrides --n")
    ap.add_argument("--iterations", type=int, default=None, help="default: optimal for known M")
    ap.add_argument("--backends", nargs="+",
                    default=["EMU:40Q:LOGICAL_NOISELESS", "EMU:40Q:LOGICAL_TARGET"])
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--out", default="results/emulator_toy.json")
    args = ap.parse_args()

    inst = toy_instance(json.loads(args.basis)) if args.basis else \
        make_instance(args.n, seed=args.seed, q_bits=args.q_bits)
    box, R2, M = inst.box_lambda1, inst.lambda1_sq, inst.n_shortest
    P = plan_layout(inst.basis, box, R2)
    m = sum(P["k"])
    k_opt, p_ideal = grover_iterations(2 ** m, M)
    k = k_opt if args.iterations is None else args.iterations
    theta = math.asin(math.sqrt(M / 2 ** m))
    p_ideal = math.sin((2 * k + 1) * theta) ** 2
    v = verify_oracle(inst.basis, box, R2, extra_x=inst.shortest_coeffs)
    qc, P, u = build_grover_circuit(inst.basis, box, R2, k)
    ops = {kk: int(vv) for kk, vv in qc.count_ops().items()}
    cyc = asap_cycles(qc)
    report = dict(basis=inst.basis.tolist(), box=box, lambda1_sq=R2, M=M, search_qubits=m,
                  iterations=k, p_success_ideal=p_ideal, oracle_check=v,
                  circuit_qubits=qc.num_qubits, ops=ops, asap_cycles=cyc, runs={})
    print(json.dumps({kk: report[kk] for kk in report if kk != "runs"}, indent=1))

    for name in args.backends:
        t0 = time.time()
        counts, tq, be = run_on_felis(qc, name, shots=args.shots)
        good = 0
        for bs, c in counts.items():
            x = np.array(decode(bs, P["k"], box))
            w = x @ inst.basis
            if 0 < int(w @ w) <= R2:
                good += c
        dur_s = None
        try:
            dur_s = float(tq.estimate_duration(be.target, unit="s"))
        except Exception:
            try:                                     # older API: scheduled duration in dt
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    dur_s = float(tq.duration) * (be.target.dt or 1e-9)
            except Exception:
                pass
        run = dict(p_success=good / args.shots, shots=args.shots,
                   top=sorted(counts.items(), key=lambda t: -t[1])[:4],
                   felis_duration_s=dur_s, sim_seconds=time.time() - t0)
        if name in PRESET_OF:
            hw = PRESETS[PRESET_OF[name]]
            tau = cycle_time(hw.distance, hw)
            p = p_cycle(hw.distance, hw.nbar, hw)
            E = qc.num_qubits * cyc * p              # expected logical faults (incl. idling)
            run.update(felis_cycles=None if dur_s is None else dur_s / tau,
                       expected_logical_faults=E,
                       p_success_predicted=math.exp(-E) * p_ideal + (1 - math.exp(-E)) * M / 2 ** m)
        report["runs"][name] = run
        print(name, json.dumps(run, default=str))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, default=str)


if __name__ == "__main__":
    main()
