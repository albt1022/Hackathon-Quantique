#!/usr/bin/env python3
"""SVP as unstructured search: classical scan / enumeration vs Grover on Felis.

For every dimension n and seed:
  1. random q-ary lattice, BKZ-reduced; exact lambda1 and M (n <= exact_max_n);
  2. rigorous coefficient box  |x_i| <= R ||B^{-1}[:,i]||;
  3. classical: C brute force over the box (measured ns/candidate, full scans
     cross-checked against M), fpylll Schnorr-Euchner enumeration (measured);
  4. quantum: exact gate count + ASAP cycles of one Grover iteration with our
     reversible oracle (Felis native gates), times the number of iterations;
  5. Felis: A&B logical cat-qubit model, (d, nbar) tuned for the error budget,
     for the EARLY / TARGET presets and a 10x what-if.
Then the crossover dimension where Felis-Grover beats each classical baseline.

Search modes
  threshold : oracle threshold R = lambda1 (known), box for R = lambda1,
              Grover pi/4 sqrt(N/M) iterations vs classical (N+1)/(M+1) candidates.
              Most favourable to the quantum side.
  minfind   : SVP from scratch.  Box for R = ||b_1||, Duerr-Hoyer minimum finding
              c_DH sqrt(N) iterations (c_DH = 22.5, their bound) vs full classical scan N.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svp_grover.lattice import make_instance                       # noqa: E402
from svp_grover.classical import (bruteforce_scan, bruteforce_throughput,  # noqa: E402
                                  enumeration_svp, log2_box)
from svp_grover.oracle import count_iteration, plan_layout, verify_oracle  # noqa: E402
from svp_grover.felis import PRESETS, estimate                        # noqa: E402

LOG2_10 = math.log2(10)


def grover_iters_log2(log2_N: float, M: int, mode: str, c_dh: float) -> float:
    """log2 of the expected number of Grover iterations (asymptotic formula)."""
    if mode == "threshold":
        # pi/4 sqrt(N/M), success ~1 for N >> M
        return math.log2(math.pi / 4) + 0.5 * (log2_N - math.log2(M))
    return math.log2(c_dh) + 0.5 * log2_N


def run(args):
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for n in args.dims:
        for seed in range(args.seeds):
            t0 = time.time()
            inst = make_instance(n, seed=seed, q_bits=args.q_bits, exact_max_n=args.exact_max_n)
            s = inst.summary()
            row = dict(n=n, seed=seed, lambda1_sq=inst.lambda1_sq, lambda1_exact=inst.lambda1_exact,
                       M=inst.n_shortest, b1_sq=inst.b1_sq, gh_sq=inst.gh ** 2,
                       max_abs_entry=s["max_abs_entry"])

            # classical throughput (same machine for every n)
            ns_cand = bruteforce_throughput(inst, steps=args.tput_steps)
            row["bf_ns_per_candidate"] = ns_cand

            # enumeration
            if n <= args.enum_max_n:
                e = enumeration_svp(inst, repeats=2 if n < 40 else 1)
                row.update(enum_seconds=e["seconds"], enum_nodes=e["nodes"], enum_ok=e["ok"])

            for mode, box, R2 in (("threshold", inst.box_lambda1, inst.lambda1_sq),
                                  ("minfind", inst.box_b1, inst.b1_sq)):
                P = plan_layout(inst.basis, box, R2)
                m = sum(P["k"])
                l2N = log2_box(box)
                pre = f"{mode}_"
                row[pre + "log2_box"] = l2N
                row[pre + "search_qubits"] = m
                # classical brute force
                if mode == "threshold":      # (N+1)/(M+1) expected candidates
                    l2cand = math.log2(2 ** l2N + 1) - math.log2(inst.n_shortest + 1)
                else:
                    l2cand = l2N
                row[pre + "bf_log2_seconds"] = l2cand + math.log2(ns_cand * 1e-9)
                # full-scan cross-check where cheap
                if mode == "threshold" and l2N <= args.full_scan_log2 and inst.lambda1_exact:
                    r = bruteforce_scan(inst.basis, box, R2)
                    row["bf_fullscan_hits"] = r["hits"]
                    row["bf_fullscan_ok"] = r["hits"] == inst.n_shortest
                # quantum
                if n <= args.count_max_n:
                    c = count_iteration(inst.basis, box, R2)
                    for kk in ("logical_qubits", "cycles", "toffoli_depth", "n_ccx", "n_cx",
                               "n_1q", "n_gates", "W", "w_v_max"):
                        row[pre + kk] = c[kk]
                    l2it = grover_iters_log2(m, inst.n_shortest, mode, args.c_dh)   # padded box 2^m
                    row[pre + "log2_iterations"] = l2it
                    it = 2 ** l2it
                    for hw_key, hw in PRESETS.items():
                        est = estimate(c["logical_qubits"], c["cycles"], it, hw, budget=args.budget)
                        row[f"{pre}{hw_key}_feasible"] = est["feasible"]
                        if est["feasible"]:
                            row[f"{pre}{hw_key}_log2_seconds"] = math.log2(est["seconds"])
                            row[f"{pre}{hw_key}_d"] = est["d"]
                            row[f"{pre}{hw_key}_nbar"] = est["nbar"]
                            row[f"{pre}{hw_key}_phys_cats"] = est["physical_cats"]
                            row[f"{pre}{hw_key}_nbar_extrapolated"] = est["nbar_extrapolated"]
                        # as-is preset code (no re-tuning): probability of zero logical errors
                        fx = estimate(c["logical_qubits"], c["cycles"], it, hw, fixed_code=True)
                        row[f"{pre}{hw_key}_asis_log10_errors"] = math.log10(max(fx["expected_errors"], 1e-300))
                    # oracle-free lower bound: one TARGET cycle (d=15) per Grover iteration
                    tau = 5 * 15 / PRESETS["TARGET"].kappa_2
                    row[pre + "lowerbound_log2_seconds"] = l2it + math.log2(tau)
            # oracle self-check
            if n <= args.verify_max_n:
                v = verify_oracle(inst.basis, inst.box_lambda1, inst.lambda1_sq,
                                  n_samples=1024, rng=seed, extra_x=inst.shortest_coeffs or ())
                row["oracle_mismatches"] = v["mismatches"]
                row["oracle_ancillas_restored"] = v["ancillas_restored"]
            row["wall_s"] = time.time() - t0
            rows.append(row)
            print(f"n={n:3d} seed={seed} log2N={row['threshold_log2_box']:.1f} "
                  f"m={row['threshold_search_qubits']} "
                  f"Q={row.get('threshold_logical_qubits', '-')} cyc={row.get('threshold_cycles', '-')} "
                  f"({row['wall_s']:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "results_per_instance.csv"), index=False)
    return df


# ------------------------------------------------------------- analysis
def fit_enum(df):
    """log2(T_enum) = a n log2 n + b n + c  on measured points with n >= 20."""
    d = df.dropna(subset=["enum_seconds"]).groupby("n")["enum_seconds"].median()
    d = d[d.index >= 20]
    if len(d) < 3:
        return None
    n = d.index.values.astype(float)
    A = np.stack([n * np.log2(n), n, np.ones_like(n)], 1)
    coef, *_ = np.linalg.lstsq(A, np.log2(d.values), rcond=None)
    return coef


def crossover(ns, log2_ratio):
    """First n where log2(T_q / T_c) goes from >0 to <=0 (linear interpolation)."""
    for i in range(1, len(ns)):
        a, b = log2_ratio[i - 1], log2_ratio[i]
        if a > 0 >= b:
            return ns[i - 1] + (ns[i] - ns[i - 1]) * a / (a - b)
    if len(ns) and log2_ratio[0] <= 0:
        return f"<= {ns[0]}"
    return None


def analyse(df, args):
    coef = fit_enum(df)
    df = df.copy()
    # smooth the classical throughput (timing noise on a shared machine):
    # ns/candidate = a + b n, least squares over all instances
    A = np.stack([np.ones(len(df)), df["n"].values.astype(float)], 1)
    tp, *_ = np.linalg.lstsq(A, df["bf_ns_per_candidate"].values, rcond=None)
    df["bf_ns_fit"] = tp[0] + tp[1] * df["n"]
    for mode in ("threshold", "minfind"):
        df[f"{mode}_bf_log2_seconds"] += np.log2(df["bf_ns_fit"] / df["bf_ns_per_candidate"])
    med = df.groupby("n").median(numeric_only=True).reset_index()
    # a preset counts as feasible at n only if it is feasible on every seed
    for mode in ("threshold", "minfind"):
        for hw in PRESETS:
            f = f"{mode}_{hw}_feasible"
            if f in df:
                allok = df.groupby("n")[f].apply(lambda s: bool(s.fillna(False).astype(bool).all())).values
                med[f] = allok
                for col in [c for c in med.columns if c.startswith(f"{mode}_{hw}_") and c != f
                            and not c.endswith("asis_log10_errors")]:
                    med.loc[~allok, col] = np.nan
    if coef is not None:
        nn = med["n"].astype(float)
        med["enum_fit_log2_seconds"] = coef[0] * nn * np.log2(nn) + coef[1] * nn + coef[2]
    if "enum_seconds" in med:
        med["enum_log2_seconds"] = np.log2(med["enum_seconds"])
    med.to_csv(os.path.join(args.out, "summary_median_by_n.csv"), index=False)

    res = {"enum_fit_log2_seconds": None if coef is None else
           dict(a_nlog2n=coef[0], b_n=coef[1], c=coef[2]),
           "bf_ns_per_candidate_fit": dict(a=tp[0], b_per_dim=tp[1])}
    ns = med["n"].tolist()
    for mode in ("threshold", "minfind"):
        for hw in PRESETS:
            col = f"{mode}_{hw}_log2_seconds"
            if col not in med:
                continue
            q = med[col].values
            bf = med[f"{mode}_bf_log2_seconds"].values
            ok = ~np.isnan(q)
            nn_ok = [n for n, o in zip(ns, ok) if o]
            x = crossover(nn_ok, list((q - bf)[ok]))
            res[f"{mode}/{hw}/vs_bruteforce_1core"] = x
            if isinstance(x, float):
                res[f"{mode}/{hw}/log10_seconds_at_crossover"] = float(
                    np.interp(x, nn_ok, q[ok])) / LOG2_10
            # vs bruteforce on P cores (classical scan is embarrassingly parallel)
            res[f"{mode}/{hw}/vs_bruteforce_{args.cores:g}cores"] = crossover(
                [n for n, o in zip(ns, ok) if o], list((q - bf + math.log2(args.cores))[ok]))
            if "enum_fit_log2_seconds" in med:
                en = med["enum_fit_log2_seconds"].values
                r = q - en
                res[f"{mode}/{hw}/vs_enumeration_1core"] = crossover(
                    [n for n, o in zip(ns, ok) if o], list(r[ok]))
                if np.isfinite(r).any():
                    res[f"{mode}/{hw}/min_log2_ratio_vs_enum"] = float(np.nanmin(r))
    for mode in ("threshold", "minfind"):
        col = f"{mode}_lowerbound_log2_seconds"
        if col in med:
            q, bf = med[col].values, med[f"{mode}_bf_log2_seconds"].values
            ok = ~np.isnan(q)
            nn_ok = [n for n, o in zip(ns, ok) if o]
            x = crossover(nn_ok, list((q - bf)[ok]))
            res[f"{mode}/oracle-free lower bound/vs_bruteforce_1core"] = x
            if isinstance(x, float):
                res[f"{mode}/oracle-free lower bound/log10_seconds_at_crossover"] = float(
                    np.interp(x, nn_ok, q[ok])) / LOG2_10
            if "enum_fit_log2_seconds" in med:
                res[f"{mode}/oracle-free lower bound/min_log2_ratio_vs_enum"] = float(
                    np.nanmin(q - med["enum_fit_log2_seconds"].values))
    res = {k: v for k, v in res.items() if not (isinstance(v, float) and math.isnan(v))}
    with open(os.path.join(args.out, "crossover.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    return med, res


def plot(med, args, mode="threshold", res=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600",
             magenta="#ee7fac", violet="#6a4ce2", text="#191919", text2="#666666", grid="#e6e6e6")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.25]))
    n = med["n"].values
    Y = 1 / LOG2_10          # log2 -> log10 seconds
    series = [
        ("Classical brute force over the box (1 core)", med[f"{mode}_bf_log2_seconds"], C["blue"], "-"),
        ("Classical enumeration, fpylll (1 core; fit beyond n=48)", med.get("enum_fit_log2_seconds"), C["orange"], "-"),
        ("Grover on Felis EARLY", med.get(f"{mode}_EARLY_log2_seconds"), C["aqua"], "-"),
        ("Grover on Felis TARGET (d, nbar re-tuned for 1% failure)", med.get(f"{mode}_TARGET_log2_seconds"), C["yellow"], "-"),
        ("Grover, what-if: kappa_2 x10, kappa_1/kappa_2 /10", med.get(f"{mode}_TARGET_x10_log2_seconds"), C["magenta"], "-"),
        ("Grover lower bound: oracle-free, 1 cycle per iteration", med.get(f"{mode}_lowerbound_log2_seconds"), C["violet"], "--"),
    ]
    for ax, zoom in zip(axes, (True, False)):
        sel = n <= 36 if zoom else np.ones_like(n, bool)
        for label, y, col, ls in series:
            if y is None:
                continue
            y = np.asarray(y, float) * Y
            ok = ~np.isnan(y) & sel
            if not ok.any():
                continue
            ax.plot(n[ok], y[ok], ls, color=col, lw=2, label=label, marker="o", ms=4)
        if "enum_log2_seconds" in med:
            y = med["enum_log2_seconds"].values * Y
            ok = ~np.isnan(y) & sel
            ax.plot(n[ok], y[ok], "o", color=C["orange"], ms=8, mfc="white", mew=2,
                    label="Enumeration, measured")
        refs = ((0, "1 s"), (math.log10(3.15e7), "1 year"), (math.log10(4.35e17), "age of universe"))
        for yv, lab in refs:
            if zoom and yv > 20:
                continue
            ax.axhline(yv, color="#c8c8c8", lw=0.9, ls=":", zorder=0)
            ax.text(n[sel].max(), yv, lab + " ", va="bottom", ha="right", fontsize=8, color=C["text2"])
        if zoom and res:
            x = res.get(f"{mode}/TARGET/vs_bruteforce_1core")
            t = res.get(f"{mode}/TARGET/log10_seconds_at_crossover")
            if isinstance(x, float) and t is not None:
                ax.annotate(f"crossover vs brute force\nn = {x:.1f}, ~10^{t:.0f} s",
                            xy=(x, t), xytext=(x - 15, t + 6), fontsize=8, color=C["text"],
                            arrowprops=dict(arrowstyle="-", color=C["text2"], lw=0.8))
        ax.set_xlabel("lattice dimension n", color=C["text"])
        ax.set_ylabel("log10(time to find a shortest vector / s)", color=C["text"])
        ax.set_title("zoom: n <= 36" if zoom else "full range", color=C["text2"], fontsize=9, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(C["text2"])
        ax.tick_params(colors=C["text2"])
        ax.grid(axis="y", color=C["grid"], lw=0.6)
    title = {"threshold": "SVP as unstructured search, known radius lambda1 (most favourable to Grover)",
             "minfind": "SVP from scratch: Duerr-Hoyer minimum finding vs full classical scan"}[mode]
    fig.suptitle(title, color=C["text"], fontsize=11, x=0.01, ha="left")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3, labelcolor=C["text"])
    if f"{mode}_EARLY_feasible" in med and not med[f"{mode}_EARLY_feasible"].fillna(0).astype(bool).any():
        fig.text(0.99, 0.955, "Felis EARLY preset: no code distance <= 301 meets the 1% budget at any n "
                 "(not plotted)", fontsize=8, color=C["text2"], ha="right")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    path = os.path.join(args.out, f"svp_time_vs_dim_{mode}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+", default=[8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--q-bits", type=int, default=10)
    ap.add_argument("--budget", type=float, default=0.01, help="total logical failure probability per search")
    ap.add_argument("--c-dh", type=float, default=22.5, help="Duerr-Hoyer constant (minfind mode)")
    ap.add_argument("--cores", type=float, default=1e4, help="classical cores for the parallel brute-force comparison")
    ap.add_argument("--exact-max-n", type=int, default=50)
    ap.add_argument("--enum-max-n", type=int, default=50)
    ap.add_argument("--count-max-n", type=int, default=80)
    ap.add_argument("--verify-max-n", type=int, default=32)
    ap.add_argument("--full-scan-log2", type=float, default=27)
    ap.add_argument("--tput-steps", type=int, default=20_000_000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    if args.analyse_only:
        df = pd.read_csv(os.path.join(args.out, "results_per_instance.csv"))
    else:
        df = run(args)
    med, res = analyse(df, args)
    for mode in ("threshold", "minfind"):
        print("plot:", plot(med, args, mode, res))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
