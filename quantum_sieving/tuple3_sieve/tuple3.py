"""2-sieve vs 3-tuple sieve on identical lattices: classical calls and exact quantum costs.

Sorbonne QI, Quantum Defense Hackathon 2026.

Both sieves are "keep the N shortest" k-list sieves (Nguyen-Vidick / Bai-Laarhoven-Stehle
style) run on the same q-ary lattice with the same sampler, until a shortest vector is in
the list (exact SVP, lambda_1 from enumeration) or the list stops improving.

  2-sieve : solutions are pairs   (x, y)    with |x - s y|^2          < max(|x|^2, |y|^2)
  3-sieve : solutions are triples (x, y, z) with |x + s1 y + s2 z|^2  < max(|x|^2,|y|^2,|z|^2),
            and (x, y) passing the configuration filter |cos(x, y)| >= 1/3 (Herold-Kirshanova).
  List sizes: N2 = 3.2 * 2^(0.2075 d)  and  N3 = 3.2 * 2^(0.1887 d)  (Engelberts et al. Table 1).

Costs are counted per round on the actual list, for each query vector x:
  classical 2  : N inner products (scan y)                                   [all pairs]
  classical 3  : N (scan y) + |Y_x| * N (scan z for each filtered y)          [HK17-style]
  quantum 2    : Grover find-all over y in L (N items, M2_x solutions)
  quantum 3    : plain Grover find-all over pairs (y, z) (N^2 items, M3_x solutions)
  quantum 3 nested : two-level amplitude amplification in the spirit of Engelberts et al.
                 (outer search over y with "has a completing z", inner Grover over z).
Quantum costs are expected iteration counts from the exact success law
sin^2((2j+1)theta) (find-all = repeated search with removal), as in qsieve.search.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # quantum_sieving/ -> qsieve package
from qsieve.lattice import qary_instance, Sampler   # noqa: E402

PI4 = math.pi / 4


def grover_find_all(N: float, M: int) -> float:
    """Expected Grover iterations to find all M marked items among N by repeated search
    with removal (sum of pi/4 sqrt(N/m)); with M = 0, one certified 'none' run ~ pi/4 sqrt(N)."""
    if N <= 0:
        return 0.0
    if M <= 0:
        return PI4 * math.sqrt(N)
    if M > 64:                                  # sum_{m=1}^{M} m^-1/2 ~ 2 sqrt(M) - 1.46
        return PI4 * math.sqrt(N) * (2 * math.sqrt(M) - 1.46 + 0.5 / math.sqrt(M))
    return PI4 * math.sqrt(N) * sum(1 / math.sqrt(m) for m in range(1, M + 1))


def canon(v: np.ndarray) -> tuple:
    """Identify v and -v."""
    nz = np.flatnonzero(v)
    return tuple(v if v[nz[0]] > 0 else -v)


class KListSieve:
    def __init__(self, inst, k: int, N: int, seed: int = 0, max_rounds: int = 40,
                 filt: float = 1 / 3, max_new: int | None = None):
        assert k in (2, 3)
        self.inst, self.k, self.N, self.max_rounds, self.filt = inst, k, N, max_rounds, filt
        self.rng = np.random.default_rng(seed)
        self.sample = Sampler(inst, self.rng)
        self.max_new = max_new or 4 * N

    def _fill(self, L: dict):
        while len(L) < self.N:
            v = self.sample()
            L.setdefault(canon(v), v)

    def run(self) -> dict:
        t0 = time.time()
        L: dict = {}
        self._fill(L)
        target = self.inst.lambda1_sq
        cost = dict(cl=0.0, q=0.0, q_nested=0.0, sols=0)
        rounds, best, stale = 0, None, 0
        for rounds in range(1, self.max_rounds + 1):
            V = np.array(list(L.values()), dtype=np.int64)
            n = np.einsum("ij,ij->i", V, V).astype(float)
            Vf = V.astype(float)
            G = Vf @ Vf.T
            best = int(n.min())
            if target is not None and best <= target:
                break
            new = self._pairs(V, n, G, cost) if self.k == 2 else self._triples(V, n, G, cost)
            before = set(L)
            for v in new:
                if v.any():
                    L.setdefault(canon(v), v)
            # keep the N shortest
            items = sorted(L.items(), key=lambda kv: int(kv[1] @ kv[1]))[: self.N]
            L = dict(items)
            if set(L) == before:                    # no progress: refresh the longest quarter
                stale += 1
                if stale >= 6:
                    break
                for key, _ in items[-max(1, self.N // 4):]:
                    L.pop(key, None)
                self._fill(L)
            else:
                stale = 0
        V = np.array(list(L.values()), dtype=np.int64)
        best = int(np.einsum("ij,ij->i", V, V).min())
        return dict(k=self.k, d=self.inst.d, seed=self.inst.seed, N=self.N, rounds=rounds,
                    success=bool(target is not None and best <= target), best_sq=best,
                    lambda1_sq=target, classical_calls=cost["cl"], quantum_calls=cost["q"],
                    quantum_nested_calls=cost["q_nested"], solutions=cost["sols"],
                    wall_s=round(time.time() - t0, 2))

    # ---------------------------------------------------------------- 2-sieve round
    def _pairs(self, V, n, G, cost):
        N = len(n)
        red = (n[:, None] + n[None, :] - 2 * np.abs(G)) < np.maximum(n[:, None], n[None, :])
        np.fill_diagonal(red, False)
        M = red.sum(1)
        cost["cl"] += N * (N - 1) / 2
        cost["q"] += sum(grover_find_all(N - 1, int(m)) for m in M)
        cost["q_nested"] = cost["q"]
        I, J = np.nonzero(np.triu(red))
        cost["sols"] += len(I)
        order = np.argsort(n[I] + n[J] - 2 * np.abs(G[I, J]))[: self.max_new]
        return [V[i] - np.sign(G[i, j]).astype(np.int64) * V[j] for i, j in zip(I[order], J[order])]

    # ---------------------------------------------------------------- 3-sieve round
    def _triples(self, V, n, G, cost):
        N = len(n)
        cosm = np.abs(G) / np.sqrt(np.outer(n, n))
        out = []
        cand = []
        for i in range(N):
            Y = np.flatnonzero(cosm[i] >= self.filt)
            Y = Y[Y != i]
            cost["cl"] += N + len(Y) * N
            if len(Y) == 0:
                cost["q"] += grover_find_all(N * N, 0)
                cost["q_nested"] += PI4 * math.sqrt(N)
                continue
            s1 = -np.sign(G[i, Y])                                   # (|Y|,)
            base = n[i] + n[Y] + 2 * s1 * G[i, Y]                    # |x + s1 y|^2
            best = None
            for s2 in (1.0, -1.0):
                val = base[:, None] + n[None, :] + 2 * s2 * G[i][None, :] + 2 * s1[:, None] * s2 * G[Y, :]
                best = val if best is None else np.minimum(best, val)
            lim = np.maximum(np.maximum(n[i], n[Y])[:, None], n[None, :])
            sol = best < lim
            sol[np.arange(len(Y)), Y] = False
            sol[:, i] = False
            Mz = sol.sum(1)                                          # completing z per y
            M3 = int(Mz.sum())
            cost["sols"] += M3
            cost["q"] += grover_find_all(N * N, M3)
            Yg = int((Mz > 0).sum())
            outer = grover_find_all(N, Yg)                           # outer AA over y
            inner_detect = PI4 * math.sqrt(N / max(1.0, Mz[Mz > 0].mean())) if Yg else PI4 * math.sqrt(N)
            cost["q_nested"] += outer * (1 + inner_detect) + sum(grover_find_all(N, int(m)) for m in Mz[Mz > 0])
            yi, zi = np.nonzero(sol)
            for a, b in zip(yi, zi):
                cand.append((best[a, b], i, Y[a], s1[a], b))
        cand.sort(key=lambda t: t[0])
        for _, i, y, s1, z in cand[: self.max_new]:
            v1 = V[i] + int(s1) * V[y]
            s2 = -1 if v1 @ V[z] > 0 else 1
            out.append(v1 + s2 * V[z])
        return out


def list_size(k: int, d: int) -> int:
    return int(math.ceil(3.2 * 2 ** ((0.2075 if k == 2 else 0.1887) * d)))


def fit(rows, key):
    d = np.array([r["d"] for r in rows], float)
    y = np.log2([max(1.0, r[key]) for r in rows])
    a, b = np.polyfit(d, y, 1)
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dims", type=int, nargs="+", default=[20, 24, 28, 32, 36])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for d in a.dims:
        for s in range(a.seeds):
            inst = qary_instance(d, seed=s)
            for k in (2, 3):
                r = KListSieve(inst, k, list_size(k, d), seed=s).run()
                rows.append(r)
                print(f"d={d:3d} seed={s} k={k} N={r['N']:5d} rounds={r['rounds']:2d} "
                      f"success={r['success']!s:5s} classical={r['classical_calls']:.3g} "
                      f"quantum={r['quantum_calls']:.3g} nested={r['quantum_nested_calls']:.3g} ({r['wall_s']} s)",
                      flush=True)
    path = os.path.join(a.out, "tuple3_vs_pair_runs.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# 2-sieve vs 3-tuple sieve: measured calls (log2 slope per dimension)", "",
             "| sieve | list size N | success | classical calls | quantum (Grover) | quantum (nested AA) |",
             "|---|---|---|---|---|---|"]
    for k in (2, 3):
        R = [r for r in rows if r["k"] == k]
        succ = sum(r["success"] for r in R) / len(R)
        sl = {key: fit(R, key)[0] for key in ("classical_calls", "quantum_calls", "quantum_nested_calls")}
        lines.append(f"| {k}-sieve | 3.2·2^{0.2075 if k == 2 else 0.1887}d | {succ:.0%} | 2^{sl['classical_calls']:.3f}d "
                     f"| 2^{sl['quantum_calls']:.3f}d | 2^{sl['quantum_nested_calls']:.3f}d |")
    lines += ["", "Asymptotic references: classical 2-sieve 0.2925 (BDGL16) / AllPairs 0.415; classical 3-sieve 0.3383 (CL23);",
              "quantum 3-sieve 0.3098 (CL23) -> 0.2846 (Engelberts et al. 2025). Small d is dominated by lower-order terms.",
              f"Per-run data: {os.path.basename(path)}"]
    with open(os.path.join(a.out, "tuple3_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
