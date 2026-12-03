"""Write results/summary.md: the numbers to quote in the presentation."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


def _slope(s, dmin=32):
    s = s[s.index >= dmin]
    return float(np.polyfit(s.index, np.log2(s.values), 1)[0]) if len(s) >= 2 else float("nan")


def write_summary(res, out):
    L = ["# qsieve-sim — results summary", ""]
    a = json.load(open(os.path.join(res, "assumptions.json")))
    L += ["## Assumptions", "", "```", json.dumps(a, indent=1), "```", ""]

    df = pd.read_csv(os.path.join(res, "sieve_runs.csv"))
    L += ["## 1. Small-scale simulation (instrumented Gauss sieve, identical instances)", ""]
    succ = df.groupby(["driver"]).success.mean()
    L += [f"- Exact-SVP success rate: classical driver {succ.get('classical', float('nan')):.0%}, "
          f"Grover-BBHT driver {succ.get('grover_bbht', float('nan')):.0%} "
          f"(dims {df.d.min()}–{df.d.max()}, {df.seed.nunique()} lattices per dim)."]
    c = df[df.driver == "classical"]
    metric = {"classical": "ip", "classical_popcount": "pc", "grover_knownM": "G", "grover_bbht": "G", "grover_popcount": "Gg"}
    L += ["", "| backend | unit | mean cost at d=%d | fitted log₂ slope (d≥32) | searches with a missed solution |" % c.d.max(),
          "|---|---|---|---|---|"]
    for b, m in metric.items():
        s = c[c.backend == b].groupby("d")[m].mean()
        fn = c[c.backend == b].groupby("d").false_negatives.mean()
        L.append(f"| {b} | {m} | {s.iloc[-1]:.3g} | {_slope(s):.3f} | {fn.iloc[-1]:.1f} |")
    s_c = c[c.backend == "classical"].groupby("d")["ip"].mean()
    s_q = c[c.backend == "grover_bbht"].groupby("d")["G"].mean()
    L += ["", f"- Query speed-up (classical scan ÷ BBHT Grover) at d={s_c.index[-1]}: ×{s_c.iloc[-1] / s_q.iloc[-1]:.1f}; "
          f"at d={s_c.index[0]}: ×{s_c.iloc[0] / s_q.iloc[0]:.1f}."]
    pr = c[c.backend == "classical_popcount"].groupby("d")["ram"].mean()
    for m in ("qram", "qroam", "qrom"):
        q = c[c.backend == "grover_popcount"].groupby("d")[f"toffoli_{m}"].mean()
        L.append(f"- Priced at d={pr.index[-1]}: classical popcount sieve 2^{np.log2(pr.iloc[-1]):.1f} RAM ops vs filtered Grover "
                 f"2^{np.log2(q.iloc[-1]):.1f} logical Toffolis with {m}.")

    g6 = os.path.join(res, "g6k_runs.csv")
    if os.path.exists(g6):
        g = pd.read_csv(g6)
        t = g.groupby(["alg"]).success.mean()
        L += ["", "## 2. G6K baseline (same lattices)", "",
              "- Success (exact λ₁ found) by G6K sieve: " + ", ".join(f"{k} {v:.0%}" for k, v in t.items()),
              f"- G6K gauss sieve wall time at d={g.d.max()}: {g[(g.alg=='gauss') & (g.d==g.d.max())].wall_time.mean()*1e3:.0f} ms (1 thread)."]

    q = pd.read_csv(os.path.join(res, "qualtran_iteration.csv"))
    q = q[(q.oracle == "popcount") & (q.n == 255)]
    L += ["", "## 3. Qualtran: one Grover iteration (popcount n=255)", "",
          "| log₂N | model | Toffolis | logical qubits | Toffoli depth |", "|---|---|---|---|---|"]
    for m_ in (20, 40, 64):
        for mod in ("qram", "qroam", "qrom"):
            r = q[(q.log2N == m_) & (q.model == mod)]
            if len(r):
                r = r.iloc[0]
                L.append(f"| {m_} | {mod} | {r.toffoli:.3g} | {r.qubits:.3g} | {r.toffoli_depth:.3g} |")
    v = pd.read_csv(os.path.join(res, "qualtran_validation.csv"))
    L += ["", f"- Fast costing vs full Qualtran decomposition: max |ΔToffoli| = {abs(v.decomposed_toffoli - v.fast_toffoli).max():.0f}."]

    cr = json.load(open(os.path.join(res, "crossovers.json")))
    L += ["", "## 4. Extrapolation (AllPairs/NV, AGPS20 conventions)", "",
          "| quantum metric | d range where quantum < classical (grid 50–800) | log₂ advantage at d = 200 / 400 / 600 / 800 |", "|---|---|---|"]
    for k, vv in cr.items():
        adv = vv["log2_advantage"]
        rg = vv.get("quantum_wins_range")
        rgs = "never" if not rg else (f"all ≥ {rg[0]}" if rg[1] == vv["grid"][1] else f"{rg[0]}–{rg[1]}")
        L.append(f"| {k} | {rgs} | " + " / ".join(str(adv.get(str(d), adv.get(d, '–'))) for d in (200, 400, 600, 800)) + " |")
    sp = pd.read_csv(os.path.join(res, "single_search_physical.csv"))
    L += ["", "## 5. One Grover search, physical (GE19-style volume model)", "",
          "| log₂N | model | iterations | logical qubits | code distance | physical qubits | quantum time | classical time (1 core) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in sp.iterrows():
        L.append(f"| {r.log2N} | {r.model} | {r.iterations:.3g} | {r.logical_qubits:.3g} | {r.code_distance} | "
                 f"{r.physical_qubits:.3g} | {_fmt_t(r.quantum_seconds)} | {_fmt_t(r.classical_seconds_1core)} |")
    open(out, "w").write("\n".join(L) + "\n")
    print(f"  wrote {out}")


def _fmt_t(s):
    if not np.isfinite(s):
        return "∞"
    for unit, k in (("yr", 3.156e7), ("d", 86400), ("h", 3600), ("min", 60), ("s", 1)):
        if s >= k:
            return f"{s / k:.3g} {unit}"
    return f"{s * 1e3:.3g} ms"
