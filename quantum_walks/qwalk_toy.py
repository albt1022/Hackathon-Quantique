"""Toy quantum-walk search for a reducing pair in a sieve bucket (exact statevector).

Sorbonne QI, Quantum Defense Hackathon 2026.

A bucket of n lattice vectors (from a real q-ary lattice) contains M reducing pairs
(|x -+ y| < max(|x|, |y|)). We look for one with the MNRS quantum walk on the Johnson
graph J(n, S): a vertex is an S-subset of the bucket, marked iff it contains a reducing
pair (Ambainis' element-distinctness walk, the walk used inside CL21's FindAllSolutions).

What is simulated exactly:
  * the Szegedy walk operator W = R_B R_A on the edge space span{|x,y> : x ~ y},
    built from the Johnson-graph transition matrix P;
  * the MNRS search: amplitude amplification from |pi> = sum_x sqrt(pi_x)|x>|p_x>, with the
    checking oracle (phase flip on marked x) and the approximate reflection about |pi>
    built from t-bit phase estimation of W (H^t, controlled W^(2^k), inverse QFT, reflect
    the ancilla about |0>, undo), simulated exactly through the spectral decomposition of W,
    with t = ceil(log2(2 pi / theta_gap)) + 1. Cost: 2(2^t - 1) walk steps per reflection.
Costs, in oracle-equivalent units: setup S (load S sketches), update U = 1 per walk step,
check C = 1 per round. Compared with Grover over all n(n-1)/2 pairs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy.linalg import schur

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "quantum_sieving"))
from qsieve.lattice import qary_instance, Sampler        # noqa: E402


def bucket(d: int, n: int, seed: int, want_M=(1, 3)):
    """n sampled lattice vectors with between want_M[0] and want_M[1] reducing pairs."""
    inst = qary_instance(d, seed=seed, exact_svp=False)
    rng = np.random.default_rng(seed)
    samp = Sampler(inst, rng)
    pool = np.array([samp() for _ in range(400)])
    for _ in range(20000):
        idx = rng.choice(len(pool), n, replace=False)
        V = pool[idx]
        nv = np.einsum("ij,ij->i", V, V)
        G = V @ V.T
        red = (nv[:, None] + nv[None, :] - 2 * np.abs(G)) < np.maximum(nv[:, None], nv[None, :])
        np.fill_diagonal(red, False)
        pairs = {(i, j) for i, j in zip(*np.nonzero(np.triu(red)))}
        if want_M[0] <= len(pairs) <= want_M[1]:
            return V, pairs
    raise RuntimeError("no bucket with the requested number of reducing pairs")


def mnrs(n: int, S: int, pairs: set, max_rounds: int = 30, extra_bits: int = 1) -> dict:
    verts = list(itertools.combinations(range(n), S))
    vid = {v: i for i, v in enumerate(verts)}
    marked = np.array([any((a, b) in pairs for a, b in itertools.combinations(v, 2)) for v in verts])
    # Johnson-graph neighbours: swap one element out, one in
    nbrs = []
    for v in verts:
        sv = set(v)
        nb = [vid[tuple(sorted((sv - {o}) | {i}))] for o in v for i in range(n) if i not in sv]
        nbrs.append(nb)
    deg = S * (n - S)
    edges = [(x, y) for x in range(len(verts)) for y in nbrs[x]]
    eid = {e: k for k, e in enumerate(edges)}
    E = len(edges)
    rev = np.array([eid[(y, x)] for (x, y) in edges])
    # R_A = 2 sum_x |a_x><a_x| - I,  a_x = deg^-1/2 sum_y |x,y>
    A = np.zeros((E, len(verts)))
    for k, (x, _) in enumerate(edges):
        A[k, x] = 1 / math.sqrt(deg)
    RA = 2 * A @ A.T - np.eye(E)
    Pm = np.eye(E)[rev]
    RB = Pm @ RA @ Pm
    W = RB @ RA
    # spectral gap of P (Johnson graph): delta = n / (S (n - S)); phase gap of W = 2 arccos(1 - delta)
    delta = n / (S * (n - S))
    theta_gap = 2 * math.acos(1 - delta)
    t = math.ceil(math.log2(2 * math.pi / theta_gap)) + extra_bits
    # exact spectral decomposition (W is real orthogonal, hence normal: complex Schur form is diagonal)
    T, Z = schur(W, output="complex")
    phi = np.angle(np.diag(T))
    D = 2 ** t
    k = np.arange(D)
    F = np.exp(-2j * np.pi * np.outer(k, k) / D) / math.sqrt(D)        # inverse QFT
    Hn = np.array([[1.0]])
    for _ in range(t):
        Hn = np.kron(Hn, np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    R0 = -np.eye(D); R0[0, 0] = 1
    # per eigenvalue: PE_j = F diag(e^{i phi_j k}) H^t, reflection block = PE_j^dag R0 PE_j
    PE = np.einsum("ab,jb,bc->jac", F, np.exp(1j * np.outer(phi, k)), Hn)
    Rblk = np.einsum("jba,bc,jcd->jad", PE.conj(), R0, PE)
    pi_state = A.sum(1) / math.sqrt(len(verts))
    flip = np.where(marked[[x for x, _ in edges]], -1.0, 1.0)
    first = np.array([x for x, _ in edges])
    Psi = np.zeros((E, D), complex)
    Psi[:, 0] = pi_state
    def p_marked(Psi):
        return float(np.sum(np.abs(Psi[marked[first], :]) ** 2))
    probs = [p_marked(Psi)]
    for _ in range(max_rounds):
        Psi = flip[:, None] * Psi                                    # checking oracle
        Phi = Z.conj().T @ Psi                                       # to the eigenbasis of W
        Phi = np.einsum("jab,jb->ja", Rblk, Phi)                     # phase-estimation reflection
        Psi = Z @ Phi
        probs.append(p_marked(Psi))
    eps = marked.mean()
    k_max = math.ceil(math.pi / (4 * math.asin(math.sqrt(eps)))) + 2 if eps > 0 else max_rounds
    k_star = int(np.argmax(probs[: k_max + 1]))                     # first amplification peak
    walk_steps_per_round = 2 * (2 ** t - 1)          # controlled W^(2^k) for PE and its inverse
    return dict(n=n, S=S, vertices=len(verts), edge_space_dim=E, marked_fraction=float(eps),
                delta=delta, phase_gap=theta_gap, pe_bits=t, probs=probs, best_round=k_star,
                p_success=probs[k_star],
                cost=S + k_star * (walk_steps_per_round + 1),
                cost_formula_mnrs=S + (1 / math.sqrt(eps)) * (1 / math.sqrt(delta) + 1))


def grover_pairs(n: int, M: int) -> dict:
    Np = n * (n - 1) // 2
    th = math.asin(math.sqrt(M / Np))
    j = max(0, int(math.floor(math.pi / (4 * th))))
    return dict(pairs=Np, M=M, iterations=j, p_success=math.sin((2 * j + 1) * th) ** 2,
                cost=2 * j + 1)        # 2 lookups (x and y) per iteration + final check


def main():
    ap = argparse.ArgumentParser(description="Toy MNRS quantum walk vs Grover for a reducing pair")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--n", type=int, nargs="+", default=[8, 10, 11])
    ap.add_argument("--S", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = []
    for n in a.n:
        V, pairs = bucket(a.d, n, a.seed)
        w = mnrs(n, a.S, pairs)
        g = grover_pairs(n, len(pairs))
        res.append(dict(walk=w, grover=g, reducing_pairs=sorted(map(list, map(lambda p: map(int, p), pairs)))))
        print(f"n={n:2d} S={a.S} M={len(pairs)} | walk: {w['vertices']} vertices, edge space {w['edge_space_dim']}, "
              f"eps={w['marked_fraction']:.3f}, PE bits={w['pe_bits']}, best after {w['best_round']} rounds, "
              f"P={w['p_success']:.3f}, cost {w['cost']} | Grover over {g['pairs']} pairs: "
              f"{g['iterations']} it, P={g['p_success']:.3f}, cost {g['cost']}")
    with open(os.path.join(a.out, "qwalk_toy.json"), "w") as f:
        json.dump(res, f, indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for r in res:
            w = r["walk"]
            ax.plot(range(len(w["probs"])), w["probs"], "-o", ms=3, label=f"walk, n={w['n']}, S={w['S']}")
        ax.set(xlabel="MNRS rounds (each = 2^t walk steps + 1 check)", ylabel="P(marked vertex)",
               title="Quantum walk on J(n,S): finding a reducing pair")
        ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "qwalk_toy.png"), dpi=130)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
