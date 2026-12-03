"""Figures for the presentation. Colors follow entities (fixed categorical order), with
marker / line-style as secondary encoding so nothing relies on color alone."""
from __future__ import annotations

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {  # entity -> (color, marker, linestyle, label)
    "classical": ("#257de0", "o", "-", "Classical scan (inner products)"),
    "classical_popcount": ("#f47230", "s", "-", "Classical + popcount filter (G6K-style)"),
    "grover_knownM": ("#00b894", "^", "--", "Grover, #solutions known (ideal)"),
    "grover_bbht": ("#f2a600", "v", "--", "Grover, BBHT (unknown #solutions)"),
    "grover_popcount": ("#ee7fac", "D", "--", "Filtered Grover (AGPS20 Alg. 2)"),
    "qram": ("#008a17", "o", "-", "Unit-cost QRAM (theory model)"),
    "qroam": ("#6a4ce2", "s", "-", "QROAM (select-swap, circuit)"),
    "qrom": ("#ec4647", "^", "-", "QROM (unary iteration, circuit)"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7, "figure.dpi": 150, "savefig.bbox": "tight",
})
METRIC = {"classical": "ip", "classical_popcount": "pc", "grover_knownM": "G",
          "grover_bbht": "G", "grover_popcount": "Gg"}


def _style(k):
    c, m, ls, lab = COL[k]
    return dict(color=c, marker=m, linestyle=ls, label=lab)


def fig_queries(res, fig):
    df = pd.read_csv(os.path.join(res, "sieve_runs.csv"))
    df = df[df.driver == "classical"]
    f, ax = plt.subplots(figsize=(7.5, 4.8))
    for b, mcol in METRIC.items():
        s = df[df.backend == b].groupby("d")[mcol].mean()
        y = np.log2(s.values)
        sel = s.index >= 32
        slope = np.polyfit(s.index[sel], y[sel], 1)[0] if sel.sum() >= 2 else float("nan")
        st = _style(b)
        st["label"] += f"  (slope {slope:.3f}·d)"
        ax.plot(s.index, y, **st)
    ax.set_xlabel("lattice dimension d")
    ax.set_ylabel("log₂ (oracle queries per SVP solve)")
    ax.set_title("Same Gauss-sieve searches, five search strategies", loc="left", color=INK)
    ax.legend(fontsize=8.5, loc="upper left")
    f.savefig(os.path.join(fig, "fig1_queries_vs_dim.png"))
    plt.close(f)


def fig_search(res, fig):
    p = os.path.join(res, "search_log_d44.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    df = df[(df.kind == "reduce_v") & (df.M >= 1)]
    x = df.N / df.M
    f, ax = plt.subplots(figsize=(7.5, 4.8))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(df), size=min(4000, len(df)), replace=False)
    for b, col in (("classical", "classical.ip"), ("grover_bbht", "grover_bbht.G"), ("grover_knownM", "grover_knownM.G")):
        c, m, _, lab = COL[b]
        ax.scatter(x.values[idx], np.maximum(df[col].values[idx], 0.5), s=6, alpha=0.25, color=c, marker=m, label=lab, edgecolors="none")
    xs = np.logspace(0, math.log10(x.max()), 50)
    ax.plot(xs, xs, color=INK2, lw=1.2, ls=":", label="N/M  (classical expectation)")
    ax.plot(xs, math.pi / 4 * np.sqrt(xs), color=INK, lw=1.2, ls="-.", label="(π/4)·√(N/M)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("N / M  (list size ÷ number of reducing partners)")
    ax.set_ylabel("cost of this search (queries / iterations)")
    ax.set_title("Per-search cost on identical instances (d = 44, single-solution searches)", loc="left", color=INK, fontsize=11)
    leg = ax.legend(fontsize=8.5, loc="upper left", markerscale=2.5)
    for h in leg.legend_handles:
        h.set_alpha(1)
    f.savefig(os.path.join(fig, "fig2_per_search_scaling.png"))
    plt.close(f)


def fig_priced(res, fig):
    df = pd.read_csv(os.path.join(res, "sieve_runs.csv"))
    df = df[df.driver == "classical"]
    f, ax = plt.subplots(figsize=(7.5, 4.8))
    s = df[df.backend == "classical_popcount"].groupby("d")["ram"].mean()
    ax.plot(s.index, np.log2(s.values), **{**_style("classical_popcount"), "label": "Classical popcount sieve — RAM instructions"})
    for m in ("qram", "qroam", "qrom"):
        q = df[df.backend == "grover_popcount"].groupby("d")[f"toffoli_{m}"].mean()
        ax.plot(q.index, np.log2(q.values), **{**_style(m), "linestyle": "--", "label": f"Filtered Grover — logical Toffolis, {COL[m][3]}"})
    ax.set_xlabel("lattice dimension d"); ax.set_ylabel("log₂ cost per SVP solve")
    ax.set_title("Pricing the simulated runs: gates, not queries", loc="left", color=INK)
    ax.legend(fontsize=8.5, loc="upper left")
    f.savefig(os.path.join(fig, "fig3_priced_small_dims.png"))
    plt.close(f)


def fig_qualtran(res, fig):
    df = pd.read_csv(os.path.join(res, "qualtran_iteration.csv"))
    df = df[(df.oracle == "popcount") & (df.n == 255)]
    f, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for m in ("qram", "qroam", "qrom"):
        s = df[df.model == m].sort_values("log2N")
        axs[0].plot(s.log2N, np.log2(s.toffoli.astype(float)), **_style(m))
        axs[1].plot(s.log2N, np.log2(s.qubits.astype(float)), **_style(m))
    axs[0].set_title("Toffolis per Grover iteration", loc="left", color=INK)
    axs[1].set_title("Logical qubits", loc="left", color=INK)
    for a in axs:
        a.set_xlabel("log₂ N (list / bucket size)")
        a.set_ylabel("log₂")
    axs[0].legend(fontsize=8.5, loc="upper left")
    f.suptitle("Qualtran: popcount oracle (n = 255) + diffusion, by data-loading model", x=0.01, y=1.03, ha="left", color=INK)
    f.savefig(os.path.join(fig, "fig4_qualtran_iteration.png"))
    plt.close(f)


def fig_crypto(res, fig):
    df = pd.read_csv(os.path.join(res, "nv_crypto.csv"))
    f, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for a, kind, ttl in ((axs[0], "toffoli", "Logical level (Toffolis vs RAM ops)"),
                         (axs[1], "ge19", "Physical level (surface-code spacetime volume)")):
        a.plot(df.d, df.log2_classical, color=COL["classical_popcount"][0], marker=None, lw=2.5,
               label="Classical NV + popcount (RAM ops)")
        for m in ("qram", "qroam", "qrom"):
            st = _style(m); st["marker"] = None; st["linestyle"] = "--"
            a.plot(df.d, df[f"log2_{kind}_{m}"], **st)
        a.axhline(128, color=INK2, lw=0.8, ls=":"); a.axhline(256, color=INK2, lw=0.8, ls=":")
        a.set_title(ttl, loc="left", color=INK, fontsize=11)
        a.set_xlabel("sieving dimension d")
    axs[0].set_ylabel("log₂ cost of one NNS (AllPairs) pass")
    axs[0].legend(fontsize=8.5, loc="upper left")
    cross = json.load(open(os.path.join(res, "crossovers.json")))
    dq = cross["log2_ge19_qram"]["crossover_d"]
    if dq:
        axs[1].axvline(dq, color=COL["qram"][0], lw=1, ls=":")
        axs[1].annotate(f"QRAM crossover d≈{dq}", (dq, 60), xytext=(dq + 15, 50), color=INK, fontsize=9)
    f.suptitle("Extrapolation to cryptographic dimensions (AllPairs / Nguyen–Vidick, AGPS20 conventions)", x=0.01, y=1.03, ha="left", color=INK)
    f.savefig(os.path.join(fig, "fig5_crypto_crossover.png"))
    plt.close(f)


def fig_exponents(res, fig):
    df = pd.read_csv(os.path.join(res, "exponents.csv"))
    df = df.iloc[::-1]
    colors = {"classical": COL["classical"][0], "quantum (QRAM)": COL["qram"][0],
              "quantum (QRAM cost N^1/3)": COL["qroam"][0]}
    hatches = {"classical": "", "quantum (QRAM)": "//", "quantum (QRAM cost N^1/3)": "xx"}
    f, ax = plt.subplots(figsize=(8.5, 6))
    y = np.arange(len(df))
    ax.barh(y, df.time, color=[colors[m] for m in df.model], hatch=[hatches[m] for m in df.model],
            edgecolor="white", linewidth=2, height=0.72)
    for yi, (t, src) in enumerate(zip(df.time, df.source)):
        ax.text(t + 0.003, yi, f"{t:.4f}  ({src})", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [f"{a} [k={k}]" for a, k in zip(df.algorithm, df.k)], fontsize=8.5)
    ax.set_xlim(0.2, 0.5)
    ax.set_xlabel("time exponent c  (cost = 2^(c·d + o(d)))")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors[m], hatch=hatches[m], label=m) for m in colors], fontsize=8.5, loc="lower right")
    ax.set_title("Asymptotic exponents for SVP sieving (literature)", loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    f.savefig(os.path.join(fig, "fig6_exponents.png"))
    plt.close(f)


def fig_g6k(res, fig):
    p = os.path.join(res, "g6k_runs.csv")
    if not os.path.exists(p):
        return
    g = pd.read_csv(p)
    s = pd.read_csv(os.path.join(res, "sieve_runs.csv"))
    s = s[(s.driver == "classical") & (s.backend == "classical")]
    f, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    algs = [a for a in ("gauss", "nv", "bgj1", "bdgl") if a in set(g.alg)]
    order = ["classical", "classical_popcount", "grover_knownM", "grover_bbht"]
    for a, key in zip(algs, order):
        gg = g[g.alg == a].groupby("d")[["wall_time", "db_size"]].mean()
        c, m, _, _ = COL[key]
        axs[0].plot(gg.index, np.log2(gg.wall_time * 1e3), color=c, marker=m, label=f"G6K {a}")
        axs[1].plot(gg.index, gg.db_size, color=c, marker=m, label=f"G6K {a} database")
    ss = s.groupby("d")[["wall_time", "list_max"]].mean()
    axs[0].plot(ss.index, np.log2(ss.wall_time * 1e3), color=INK2, marker="x", ls=":", label="this simulator (Python, + shadows)")
    axs[1].plot(ss.index, ss.list_max, color=INK2, marker="x", ls=":", label="this simulator: max list size")
    axs[0].set_ylabel("log₂ wall time (ms), 1 thread"); axs[1].set_ylabel("vectors stored")
    for a in axs:
        a.set_xlabel("lattice dimension d"); a.legend(fontsize=8.5)
    axs[0].set_title("Classical baseline: G6K on the same lattices", loc="left", color=INK)
    axs[1].set_title("Memory: list / database size", loc="left", color=INK)
    f.savefig(os.path.join(fig, "fig7_g6k_baseline.png"))
    plt.close(f)


def make_all(res, fig):
    for fn in (fig_queries, fig_search, fig_priced, fig_qualtran, fig_crypto, fig_exponents, fig_g6k):
        try:
            fn(res, fig)
            print(f"  {fn.__name__}: ok")
        except FileNotFoundError as e:
            print(f"  {fn.__name__}: skipped ({e.filename} missing)")
