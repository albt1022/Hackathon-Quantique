#!/usr/bin/env python3
"""Quantum enumeration (Montanaro backtracking / Aono-Nguyen-Shen) vs classical
enumeration, costed on Alice & Bob Felis with the same arithmetic primitives,
gate counter and Felis model as run_experiment.py (Grover over the box).

Per (n, seed): same instances as run_experiment.py (q-ary, BKZ-20), R = lambda1.
  * tree: alive nodes per level -- exact (C enumerator) for n <= --exact-tree-max,
    Gaussian-heuristic profile x calibration factor beyond;
    padded walk tree T_q = 1 + sum_k N_k 2^{b_{k-1}};
  * classical enumeration: fpylll measured (n <= 48), else T_alive x measured ns/node;
  * one controlled walk step R_B R_A: exact gate count + ASAP cycles (n <= --count-max-n),
    power-law fit beyond;
  * walk steps:
      optimistic   = 32 sqrt(T_q n) * log2 n   (Bai et al. 2023 bound on controlled-U per
                     phase estimation; Montanaro's unique-solution path sampling, K = 1)
      conservative = 32 sqrt(T_q n) * 79 * n   (K = 79 repetitions for delta <= 0.1 as in
                     Bai et al.; n rounds of Montanaro's search-by-detection)
  * Felis: logical cat-qubit model, (d, nbar) re-tuned for a 1% failure budget.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                              # qenum.py, enum_tree.c
sys.path.insert(0, os.path.join(_HERE, "..", "svp_quantum"))           # shared svp_grover package
from svp_grover.lattice import make_instance                                   # noqa: E402
from svp_grover.classical import enumeration_svp                               # noqa: E402
from qenum import (gso, exact_profile, gh_profile, child_bits,       # noqa: E402
                              padded_tree_size, count_walk_step, verify_predicate)
from svp_grover.felis import PRESETS, estimate                                  # noqa: E402

LOG2_10 = math.log2(10)
C_PE, K_REP = 32, 79


def run(args):
    rows = []
    for n in args.dims:
        for seed in range(args.seeds):
            t0 = time.time()
            inst = make_instance(n, seed=seed, q_bits=args.q_bits, exact_max_n=args.exact_max_n)
            R2 = inst.lambda1_sq * (1 + 1e-9)
            mu, r = gso(inst.basis)
            b = child_bits(r, R2)
            G = gh_profile(r, R2)
            row = dict(n=n, seed=seed, lambda1_exact=inst.lambda1_exact,
                       log2_alive_gh=math.log2(G.sum()),
                       log2_Tq_gh=math.log2(padded_tree_size(G, b)),
                       mean_child_bits=float(np.mean(b)))
            if n <= args.exact_tree_max and inst.lambda1_exact:
                N = exact_profile(mu, r, R2)
                if N is not None:
                    row["log2_alive_exact"] = math.log2(N.sum())
                    row["log2_Tq_exact"] = math.log2(padded_tree_size(N, b))
            if n <= args.enum_max_n and inst.lambda1_exact:
                e = enumeration_svp(inst, repeats=2 if n < 40 else 1)
                row.update(enum_seconds=e["seconds"], enum_nodes=e["nodes"], enum_ok=e["ok"])
            if n <= args.count_max_n:
                c = count_walk_step(inst.basis, inst.box_lambda1, inst.lambda1_sq,
                                    rot_gates=args.rot_gates)
                row.update({f"step_{k}": v for k, v in c.items()})
            if n <= args.verify_max_n:
                v = verify_predicate(inst.basis, inst.box_lambda1, inst.lambda1_sq,
                                     n_samples=512, seed=seed)
                row["pred_mismatches"] = v["mismatches"] + v["centre_mismatches"]
                row["pred_ancillas_restored"] = v["ancillas_restored"]
            row["wall_s"] = time.time() - t0
            rows.append(row)
            print(f"n={n:3d} seed={seed} log2T_q(gh)={row['log2_Tq_gh']:.1f} "
                  f"exact={row.get('log2_Tq_exact', float('nan')):.1f} "
                  f"Q={row.get('step_logical_qubits', '-')} cyc={row.get('step_cycles', '-')} "
                  f"({row['wall_s']:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "qenum_per_instance.csv"), index=False)
    return df


def crossover(ns, d):
    for i in range(1, len(ns)):
        if d[i - 1] > 0 >= d[i]:
            return ns[i - 1] + (ns[i] - ns[i - 1]) * d[i - 1] / (d[i - 1] - d[i])
    return None


def analyse(df, args):
    df = df.copy()
    res = {}
    # calibration: exact / GH tree sizes
    both = df.dropna(subset=["log2_alive_exact"])
    both = both[both.n >= 20]
    cal_alive = float(np.median(both.log2_alive_exact - both.log2_alive_gh))
    cal_tq = float(np.median(both.log2_Tq_exact - both.log2_Tq_gh))
    res["log2_calibration_exact_over_gh"] = dict(alive=cal_alive, T_q=cal_tq)
    df["log2_alive"] = df["log2_alive_exact"].fillna(df.log2_alive_gh + cal_alive)
    df["log2_Tq"] = df["log2_Tq_exact"].fillna(df.log2_Tq_gh + cal_tq)
    # classical: seconds per alive node, measured with fpylll
    m = df.dropna(subset=["enum_seconds", "log2_alive_exact"])
    m = m[m.n >= 32]
    log2_s_per_node = float(np.median(np.log2(m.enum_seconds) - m.log2_alive_exact))
    res["classical_ns_per_alive_node"] = 1e9 * 2 ** log2_s_per_node
    df["enum_log2_seconds"] = np.where(df.enum_seconds.notna(), np.log2(df.enum_seconds),
                                       df.log2_alive + log2_s_per_node)
    df["enum_measured"] = df.enum_seconds.notna()
    # walk-step cost: exact where counted, power law beyond (fit n >= 24)
    cnt = df.dropna(subset=["step_cycles"])
    fit = cnt[cnt.n >= 24].groupby("n").median(numeric_only=True)
    ln = np.log(fit.index.values.astype(float))
    pc = np.polyfit(ln, np.log(fit.step_cycles.values), 1)
    pq = np.polyfit(ln, np.log(fit.step_logical_qubits.values), 1)
    res["walk_step_fit"] = dict(cycles=f"{math.exp(pc[1]):.3g} n^{pc[0]:.2f}",
                                qubits=f"{math.exp(pq[1]):.3g} n^{pq[0]:.2f}")
    nn = df.n.astype(float)
    df["step_cycles_used"] = df.step_cycles.fillna(np.exp(pc[1]) * nn ** pc[0])
    df["step_qubits_used"] = df.step_logical_qubits.fillna(np.exp(pq[1]) * nn ** pq[0])
    df["step_counted"] = df.step_cycles.notna()
    for sc in ("opt", "cons"):
        base = math.log2(C_PE) + 0.5 * (df.log2_Tq + np.log2(nn))
        extra = np.log2(np.log2(nn)) if sc == "opt" else math.log2(K_REP) + np.log2(nn)
        df[f"{sc}_log2_steps"] = base + extra
    # Felis
    for i, row in df.iterrows():
        pe_qubits = math.ceil(math.log2(C_PE) + 0.5 * (row.log2_Tq + math.log2(row.n)))
        Q = int(row.step_qubits_used) + pe_qubits
        for sc in ("opt", "cons"):
            steps = 2 ** row[f"{sc}_log2_steps"]
            for hw_key, hw in PRESETS.items():
                est = estimate(Q, int(row.step_cycles_used), steps, hw, budget=args.budget)
                df.loc[i, f"{sc}_{hw_key}_feasible"] = est["feasible"]
                if est["feasible"]:
                    df.loc[i, f"{sc}_{hw_key}_log2_seconds"] = math.log2(est["seconds"])
                    df.loc[i, f"{sc}_{hw_key}_d"] = est["d"]
                    df.loc[i, f"{sc}_{hw_key}_nbar"] = est["nbar"]
                    df.loc[i, f"{sc}_{hw_key}_phys_cats"] = est["physical_cats"]
        tau = 5 * 15 / PRESETS["TARGET"].kappa_2
        df.loc[i, "lowerbound_log2_seconds"] = row["opt_log2_steps"] + math.log2(tau)
        df.loc[i, "Q_total"] = Q
    df.to_csv(os.path.join(args.out, "qenum_per_instance_costed.csv"), index=False)

    med = df.groupby("n").median(numeric_only=True).reset_index()
    for sc in ("opt", "cons"):
        for hw in PRESETS:
            f = f"{sc}_{hw}_feasible"
            if f not in df:
                continue
            allok = df.groupby("n")[f].apply(lambda s: bool(s.fillna(False).astype(bool).all())).values
            med[f] = allok
            if f not in df:
                continue
            for col in [c for c in med.columns if c.startswith(f"{sc}_{hw}_") and c != f]:
                med.loc[~allok, col] = np.nan
    # bring in the Grover-over-the-box results for the same instances
    gpath = os.path.join(args.out, "summary_median_by_n.csv")
    if os.path.exists(gpath):
        g = pd.read_csv(gpath)[["n", "threshold_bf_log2_seconds", "threshold_TARGET_log2_seconds"]]
        med = med.merge(g, on="n", how="left")
    med.to_csv(os.path.join(args.out, "qenum_summary_median_by_n.csv"), index=False)

    ns = med.n.tolist()
    for sc in ("opt", "cons"):
        for hw in PRESETS:
            col = f"{sc}_{hw}_log2_seconds"
            if col not in med:
                res[f"{sc}/{hw}/vs_enum_1core"] = "infeasible at every n"
                continue
            q = med[col].values
            ok = ~np.isnan(q)
            if not ok.any():
                res[f"{sc}/{hw}/vs_enum_1core"] = "infeasible at every n"
                continue
            nn_ok = [x for x, o in zip(ns, ok) if o]
            for cores in (1, args.cores):
                dlt = list((q - med.enum_log2_seconds.values + math.log2(cores))[ok])
                x = crossover(nn_ok, dlt)
                key = f"{sc}/{hw}/vs_enum_{'1core' if cores == 1 else f'{cores:g}cores'}"
                res[key] = x if x is not None else f"none for n <= {max(nn_ok)}"
                if x is not None:
                    res[key + "/log10_seconds"] = float(np.interp(x, nn_ok, q[ok])) / LOG2_10
                    for extra in ("nbar", "d", "phys_cats"):
                        c2 = f"{sc}_{hw}_{extra}"
                        res[key + f"/{extra}"] = float(np.interp(x, nn_ok, med[c2].values[ok]))
    q = med.lowerbound_log2_seconds.values
    x = crossover(ns, list(q - med.enum_log2_seconds.values))
    res["oracle-free lower bound/vs_enum_1core"] = x
    if x is not None:
        res["oracle-free lower bound/vs_enum_1core/log10_seconds"] = float(np.interp(x, ns, q)) / LOG2_10
    # quantum enumeration vs Grover over the box
    if "threshold_TARGET_log2_seconds" in med:
        d = (med.threshold_TARGET_log2_seconds - med.opt_TARGET_log2_seconds).values / LOG2_10
        res["log10(Grover_box / qenum_opt) on TARGET by n"] = {
            int(a): round(float(b), 1) for a, b in zip(ns, d) if not np.isnan(b)}
    with open(os.path.join(args.out, "qenum_crossover.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    return med, res


def plot(med, args, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600",
             magenta="#ee7fac", green="#008a17", violet="#6a4ce2",
             text="#191919", text2="#666666", grid="#e6e6e6")
    fig, ax = plt.subplots(figsize=(11, 6.4), dpi=150)
    n = med.n.values
    Y = 1 / LOG2_10

    def line(y, label, col, ls="-", mark=True):
        y = np.asarray(y, float) * Y
        ok = ~np.isnan(y)
        if ok.any():
            ax.plot(n[ok], y[ok], ls, color=col, lw=2, label=label, marker="o" if mark else None, ms=3.5)

    line(med.enum_log2_seconds, "Classical enumeration, fpylll (1 core; GH tree beyond n=48)", C["orange"])
    line(med.get("threshold_bf_log2_seconds"), "Classical brute force over the box (1 core)", C["blue"])
    line(med.get("threshold_TARGET_log2_seconds"), "Grover over the box, Felis TARGET", C["aqua"])
    lo = med.opt_TARGET_log2_seconds.values * Y
    hi = med.cons_TARGET_log2_seconds.values * Y
    ok = ~np.isnan(lo) & ~np.isnan(hi)
    ax.fill_between(n[ok], lo[ok], hi[ok], color=C["yellow"], alpha=0.18, lw=0)
    line(med.opt_TARGET_log2_seconds, "Quantum enumeration, Felis TARGET (optimistic)", C["yellow"])
    line(med.cons_TARGET_log2_seconds, "Quantum enumeration, Felis TARGET (conservative)", C["yellow"], "--", False)
    line(med.opt_TARGET_x10_log2_seconds, "Quantum enumeration, TARGET x10 what-if (optimistic)", C["magenta"])
    line(med.lowerbound_log2_seconds, "Quantum enumeration lower bound: 1 cycle per walk step", C["violet"], ":", False)
    m = med.enum_measured.values > 0.5 if "enum_measured" in med else np.zeros_like(n, bool)
    ax.plot(n[m], med.enum_log2_seconds.values[m] * Y, "o", color=C["orange"], ms=7, mfc="white",
            mew=1.8, label="Enumeration, measured")
    for yv, lab in ((0, "1 s"), (math.log10(3.15e7), "1 year"), (math.log10(4.35e17), "age of universe")):
        ax.axhline(yv, color="#c8c8c8", lw=0.9, ls=":", zorder=0)
        ax.text(n.max(), yv, lab + " ", va="bottom", ha="right", fontsize=8, color=C["text2"])
    x = res.get("opt/TARGET/vs_enum_1core")
    if isinstance(x, float):
        t = res["opt/TARGET/vs_enum_1core/log10_seconds"]
        ax.annotate(f"quantum enumeration overtakes classical\nn = {x:.0f}, ~10^{t:.0f} s",
                    xy=(x, t), xytext=(x - 45, t + 12), fontsize=8, color=C["text"],
                    arrowprops=dict(arrowstyle="-", color=C["text2"], lw=0.8))
    ax.set_ylim(-6, min(120, np.nanmax(med.cons_TARGET_log2_seconds.values * Y) + 5))
    ax.set_xlabel("lattice dimension n (BKZ-20 preprocessed q-ary lattices, R = lambda1)", color=C["text"])
    ax.set_ylabel("log10(time to find a shortest vector / s)", color=C["text"])
    ax.set_title("Structured vs unstructured quantum search for SVP on Alice & Bob Felis",
                 color=C["text"], fontsize=11, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["text2"])
    ax.tick_params(colors=C["text2"])
    ax.grid(axis="y", color=C["grid"], lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2,
              labelcolor=C["text"])
    if not med.get("opt_EARLY_feasible", pd.Series([0])).fillna(0).astype(bool).any():
        ax.text(0.01, 0.98, "Felis EARLY preset: infeasible at every n (not plotted)",
                transform=ax.transAxes, fontsize=8, color=C["text2"], va="top")
    fig.tight_layout()
    path = os.path.join(args.out, "qenum_vs_classical.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+",
                    default=[8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 80, 88, 96, 104,
                             112, 120, 128, 136, 144])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--q-bits", type=int, default=10)
    ap.add_argument("--budget", type=float, default=0.01)
    ap.add_argument("--cores", type=float, default=1e4)
    ap.add_argument("--rot-gates", type=int, default=200,
                    help="native 1q gates per synthesised rotation (~6 log2(1/eps), eps ~ 1e-10)")
    ap.add_argument("--exact-max-n", type=int, default=50)
    ap.add_argument("--exact-tree-max", type=int, default=48)
    ap.add_argument("--enum-max-n", type=int, default=48)
    ap.add_argument("--count-max-n", type=int, default=64)
    ap.add_argument("--verify-max-n", type=int, default=24)
    ap.add_argument("--out", default="results")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = (pd.read_csv(os.path.join(args.out, "qenum_per_instance.csv")) if args.analyse_only
          else run(args))
    med, res = analyse(df, args)
    print("plot:", plot(med, args, res))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
