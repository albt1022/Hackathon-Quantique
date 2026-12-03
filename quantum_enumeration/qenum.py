"""Quantum lattice enumeration (Montanaro backtracking, as proposed by
Aono-Nguyen-Shen 2018) costed with the same arithmetic primitives, the same
gate counter and the same Felis model as the Grover experiment.

Tree.  The walk runs on a *padded* enumeration tree: a node at level k is an
assignment (x_k..x_{n-1}) with partial projected norm ell_k <= R^2 ("alive").
Its children are ALL 2^{b_{k-1}} offset slots x_{k-1} = round(c_{k-1}) + delta,
delta in [-w, w] padded to a power of two (w = floor(R/||b*_{k-1}|| + 1/2)).
Children that violate the bound are leaves (the predicate rejects them).  So

    T_q = 1 + sum_k N_k * 2^{b_{k-1}}       (N_k = alive nodes at level k)

which needs no per-child predicate calls inside the diffusion (unlike
Bai et al. 2023, who call P for each of the d children) at the price of the
padding factor in T.

Walk step.  U = R_B R_A.  Each reflection =
    compute(anchor bits, predicate P on the anchor node, child centre)
    -> controlled diffusion D_x on (flag, child register) of the anchor level
    -> uncompute.
The predicate is fixed-point Gram-Schmidt arithmetic:
    z_j  = sum_{i>j} round(2^f mu_ij) x_i            (NAF constant MACs)
    y'_j = 2^f x_j + z_j  ~ 2^f (x_j + sum mu_ij x_i)
    S    = sum_j [j >= anchor level] y'_j^2 * round(2^g r_j / R^2)
    alive = S <= 2^{2f+g} (1 + slack)
built from the same Cuccaro adders / NAF multiply-accumulate / squaring /
adder tree / carry-chain comparator as the Grover oracle, and checked
classically on basis states (BitSink).
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np
from fpylll import GSO, IntegerMatrix

from svp_grover.oracle import (Alloc, BitSink, CountSink, Recorder, and_ladder, carry_chain_ge,
                     cuccaro_add, cuccaro_sub, load_const, naf, _bits)

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "enum_tree.c"
_BIN = _HERE / "_enum_tree_bin"


# ------------------------------------------------------------------ GSO
def gso(B: np.ndarray):
    A = IntegerMatrix.from_matrix(B.tolist())
    M = GSO.Mat(A)
    M.update_gso()
    n = B.shape[0]
    mu = np.array([[M.get_mu(i, j) if i > j else (1.0 if i == j else 0.0) for j in range(n)]
                   for i in range(n)])
    r = np.array([M.get_r(i, i) for i in range(n)])
    return mu, r


# ---------------------------------------------------------- tree profile
def _ensure_bin():
    if not _BIN.exists() or _BIN.stat().st_mtime < _SRC.stat().st_mtime:
        subprocess.run([os.environ.get("CC", "gcc"), "-O3", "-march=native", "-o", str(_BIN),
                        str(_SRC), "-lm"], check=True)
    return _BIN


def exact_profile(mu, r, R2, max_nodes=300_000_000):
    """Alive nodes per level (index k = level k), exact, or None if aborted."""
    n = len(r)
    payload = f"{n} {R2!r} {int(max_nodes)}\n"
    payload += " ".join(repr(float(v)) for v in mu.ravel()) + "\n"
    payload += " ".join(repr(float(v)) for v in r) + "\n"
    out = subprocess.run([str(_ensure_bin())], input=payload, capture_output=True,
                         text=True, check=True).stdout.split()
    N = np.array([float(v) for v in out[:n]])
    return N if out[n] == "1" else None


def gh_profile(r, R2):
    """Gaussian-heuristic estimate: N_k ~ 1/2 V_{n-k}(R) / prod_{j>=k} sqrt(r_j)."""
    n = len(r)
    N = np.zeros(n)
    logR = 0.5 * math.log(R2)
    for k in range(n):
        m = n - k
        logV = (m / 2) * math.log(math.pi) - math.lgamma(m / 2 + 1) + m * logR
        N[k] = 0.5 * math.exp(logV - 0.5 * float(np.sum(np.log(r[k:]))))
    return N


def child_bits(r, R2):
    """b_k = qubits of the offset register for x_k (slots 2 floor(rho+1/2) + 1)."""
    n = len(r)
    b = []
    for k in range(n):
        rho = math.sqrt(R2 / r[k])
        slots = 2 * math.floor(rho + 0.5) + 1
        if k == n - 1:                                   # root: x_{n-1} >= 0
            slots = math.floor(rho) + 1
        b.append(max(1, math.ceil(math.log2(slots))))
    return b


def padded_tree_size(N, b):
    """T_q = 1 + sum over parents of their 2^b child slots.
    Parent of level k is level k+1 (root for k = n-1)."""
    n = len(N)
    T = 1.0 + 2.0 ** b[n - 1]                            # root's slots
    for k in range(n - 1):
        T += N[k + 1] * 2.0 ** b[k]
    return T


# ------------------------------------------------------------ predicate
def plan_predicate(mu, r, R2, box, f_extra=7, g_extra=10, slack_bits=6):
    n = len(r)
    k_bits = [math.ceil(math.log2(2 * c + 1)) if c > 0 else 0 for c in box]
    xmax = [max(c, (1 << kb) - 1 - c) if kb > 0 else 0 for c, kb in zip(box, k_bits)]
    f = max(1, math.ceil(math.log2(max(1, n * max(xmax))))) + f_extra
    g = max(0, math.ceil(math.log2(R2 / min(r)))) + g_extra
    Mfix = [[int(round((1 << f) * mu[i, j])) if i > j else 0 for j in range(n)] for i in range(n)]
    Rfix = [int(round((1 << g) * r[j] / R2)) for j in range(n)]
    zmax = [sum(abs(Mfix[i][j]) * xmax[i] for i in range(j + 1, n)) for j in range(n)]
    ymax = [(xmax[j] << f) + zmax[j] for j in range(n)]
    w_y = [_bits(v) + 1 for v in ymax]                   # signed
    pmax = [ymax[j] ** 2 * max(Rfix[j], 1) for j in range(n)]
    W = _bits(sum(pmax))
    thr = (1 << (2 * f + g)) + (1 << (2 * f + g - slack_bits))
    W = max(W, _bits(thr + 1))
    return dict(n=n, k=k_bits, xmax=xmax, f=f, g=g, M=Mfix, Rfix=Rfix, w_y=w_y, W=W, thr=thr,
                box=box)


def _const_mac(g, al, src, dst, const):
    """dst += const * src  (mod 2^len(dst)), src unsigned, const signed int."""
    if const == 0 or not src:
        return
    for shift, sgn in naf(const):
        if shift >= len(dst):
            continue
        (cuccaro_add if sgn > 0 else cuccaro_sub)(g, al, src, dst[shift:])


def build_predicate(g, al: Alloc, P: dict, u: list, mask: list, with_centres: bool = False):
    """Compute half of P(anchor node).  u[i]: offset-binary x_i registers,
    mask[j]: qubit = 1 iff level j is assigned in the anchor node.
    Returns (ge_qubit, keep, centres): ge = [S > thr] (i.e. NOT alive);
    centres[j] = round(-c_j) = round(z_j / 2^f) (two's complement), the child
    centre for level j, copied out of the z_j register before the diagonal term."""
    n, f, W = P["n"], P["f"], P["W"]
    keep, y = [], []
    for j in range(n):
        yj = al.get(P["w_y"][j])
        keep += yj
        const = -sum(P["M"][i][j] * P["box"][i] for i in range(j + 1, n)) + (1 << (f - 1))
        load_const(g, yj, const)
        y.append(yj)
    for s_ in range(1, n):                               # off-diagonal: z_j = sum_{i>j} M_ij x_i
        for j in range(n):
            i = j + s_
            if i >= n or P["k"][i] == 0:
                continue
            _const_mac(g, al, u[i], y[j], P["M"][i][j])
    centres = []
    for j in range(n):                                   # round(z_j/2^f) = high bits of z_j + 2^(f-1)
        hi = y[j][f:]
        if with_centres:
            cj = al.get(len(hi))
            keep += cj
            for a, b_ in zip(hi, cj):
                g.cx(a, b_)
            centres.append(cj)
        # y'_j = z_j + 2^f x_j  :  remove the 2^(f-1) bias, add 2^f (u_j - c_j)
        cst = al.get(len(y[j]))
        load_const(g, cst, -(1 << (f - 1)) - (P["box"][j] << f))
        cuccaro_add(g, al, cst, y[j])
        load_const(g, cst, -(1 << (f - 1)) - (P["box"][j] << f))
        al.put(cst)
        if P["k"][j]:
            _const_mac(g, al, u[j], y[j], 1 << f)
    prods = []
    for j in range(n):
        yj = y[j]
        sgn, mag = yj[-1], yj[:-1]
        for q in mag:
            g.cx(sgn, q)
        cuccaro_add(g, al, [sgn], mag)
        m = len(mag)
        wq = min(W, 2 * m)
        sq = al.get(wq)
        keep += sq
        for t in range(m):
            if t >= wq:
                break
            t0 = max(g.ready_time(q) for q in mag)
            ct = al.get(1, not_after=t0)[0]
            tmp = al.get(m, not_after=t0)
            g.ccx(mag[t], mask[j], ct)                   # masked: unassigned levels add 0
            for i in range(m):
                g.ccx(ct, mag[i], tmp[i])
            cuccaro_add(g, al, tmp[: max(0, min(m, wq - t))], sq[t:])
            for i in range(m):
                g.ccx(ct, mag[i], tmp[i])
            g.ccx(mag[t], mask[j], ct)
            al.put(tmp + [ct])
        pr = al.get(W)
        keep += pr
        _const_mac(g, al, sq, pr, P["Rfix"][j])
        prods.append(pr)
    while len(prods) > 1:                                # adder tree (full width W)
        nxt = []
        for a in range(0, len(prods) - 1, 2):
            cuccaro_add(g, al, prods[a], prods[a + 1])
            nxt.append(prods[a + 1])
        if len(prods) % 2:
            nxt.append(prods[-1])
        prods = nxt
    S = prods[0]
    ge, anc = carry_chain_ge(g, al, S, P["thr"] + 1)
    keep += anc
    return ge, keep, centres


def verify_predicate(B, box, R2, n_samples=2048, seed=0):
    """BitSink check of the fixed-point predicate against float GSO, on random
    (assignment, level) pairs plus all prefixes of a shortest vector."""
    rng = np.random.default_rng(seed)
    n = B.shape[0]
    mu, r = gso(B)
    P = plan_predicate(mu, r, R2, box)
    k = P["k"]
    # candidate nodes: random small coefficient prefixes, biased towards alive ones
    X = []
    L = []
    for _ in range(n_samples):
        lev = int(rng.integers(0, n))
        x = np.zeros(n, dtype=np.int64)
        for i in range(lev, n):
            if k[i]:
                x[i] = int(rng.integers(-min(box[i], 2), min(box[i], 2) + 1))
        X.append(x); L.append(lev)
    X = np.array(X); L = np.array(L)
    batch = len(X)
    cs = CountSink(); al = Alloc(cs)
    u = [al.get(ki) for ki in k]; mask = al.get(n)
    build_predicate(cs, al, P, u, mask, with_centres=True)
    sink = BitSink(al.n, batch)
    al = Alloc(sink)
    u = [al.get(ki) for ki in k]; mask = al.get(n)
    for i in range(n):
        ui = X[:, i] + box[i]
        for b_, q in enumerate(u[i]):
            sink.bits[q] = ((ui >> b_) & 1).astype(bool)
    for j in range(n):
        sink.bits[mask[j]] = (j >= L)
    rec = Recorder(sink)
    ge, keep, cen = build_predicate(rec, al, P, u, mask, with_centres=True)
    alive_circ = ~sink.bits[ge]
    # float reference: ell_level <= R2
    Y = X + np.array([[sum(mu[i, j] * X[s, i] for i in range(j + 1, n)) for j in range(n)]
                      for s in range(batch)])
    ell = np.array([np.sum((Y[s, L[s]:] ** 2) * r[L[s]:]) for s in range(batch)])
    alive_true = ell <= R2
    # centres: round(z_j / 2^f) must equal round(sum_{i>j} mu_ij x_i) (= -round(c_j))
    cen_bad = 0
    for j in range(n):
        reg = cen[j]
        val = sum((sink.bits[q].astype(np.int64) << b_ for b_, q in enumerate(reg)),
                  np.zeros(batch, dtype=np.int64))
        if len(reg):
            val = np.where(val >= (1 << (len(reg) - 1)), val - (1 << len(reg)), val)
        ref = np.floor(np.array([sum(mu[i, j] * X[s, i] for i in range(j + 1, n)) for s in range(batch)]) + 0.5)
        # fixed-point rounding may differ only when the true value is within ~2^-6 of a half-integer
        frac = np.abs(np.array([sum(mu[i, j] * X[s, i] for i in range(j + 1, n)) for s in range(batch)]) % 1 - 0.5)
        cen_bad += int(((val != ref) & (frac > 2 ** -6)).sum())
    # disagreements are only allowed inside the slack band (R2, R2 (1+2^-6)]
    band = (ell > R2) & (ell <= R2 * (1 + 2.0 ** -5))
    bad = (alive_circ != alive_true) & ~band
    for name, a in reversed(rec.log):
        getattr(sink, name)(*a)
    inputs = {q for reg in u for q in reg} | set(mask)
    clean = not any(sink.bits[q].any() for q in range(al.n) if q not in inputs)
    return dict(n_checked=batch, n_alive=int(alive_true.sum()), mismatches=int(bad.sum()),
                band_flips=int(((alive_circ != alive_true) & band).sum()), centre_mismatches=cen_bad,
                ancillas_restored=bool(clean), f=P["f"], g=P["g"], W=P["W"])


# ------------------------------------------------------------- walk step
def _rotation(g, q, n_gates):
    """Single-qubit rotation synthesised in Clifford+T: `n_gates` native 1q gates
    on Felis (T, H, S each one cycle).  Emitted as h/z placeholders."""
    for i in range(n_gates):
        (g.h if i % 2 else g.z)(q)


def _ctrl_rotation(g, ctrl, q, n_gates):
    """Controlled-R_y(theta) = R_y(theta/2) CX R_y(-theta/2) CX."""
    _rotation(g, q, n_gates); g.cx(ctrl, q); _rotation(g, q, n_gates); g.cx(ctrl, q)


def _ctrl_h(g, ctrl, q):
    """Controlled-H in Clifford+T: S H T CX T^dag H S^dag  (1 CX + 6 1q)."""
    for _ in range(3):
        g.h(q)
    g.cx(ctrl, q)
    for _ in range(3):
        g.h(q)


def _mcz(g, al, qs):
    """Multi-controlled Z on qs (AND ladder, CZ = H CX H, unladder)."""
    if len(qs) == 1:
        g.z(qs[0]); return
    if len(qs) == 2:
        g.h(qs[1]); g.cx(qs[0], qs[1]); g.h(qs[1]); return
    rec = Recorder(g)
    anc = al.get(len(qs) - 2)
    rec.ccx(qs[0], qs[1], anc[0])
    for i in range(2, len(qs) - 1):
        rec.ccx(qs[i], anc[i - 2], anc[i - 1])
    g.h(qs[-1]); g.cx(anc[-1], qs[-1]); g.h(qs[-1])
    for nm, a in reversed(rec.log):
        getattr(g, nm)(*a)
    al.put(anc)


def _ctrl_add(g, al, ctrl, a, b, subtract=False):
    """b +-= a controlled on ctrl: AND-copy a into tmp, Cuccaro, un-copy."""
    tmp = al.get(len(a))
    for x, t in zip(a, tmp):
        g.ccx(ctrl, x, t)
    (cuccaro_sub if subtract else cuccaro_add)(g, al, tmp[:len(b)], b)
    for x, t in zip(a, tmp):
        g.ccx(ctrl, x, t)
    al.put(tmp)


def build_reflection(sink, al: Alloc, P: dict, u: list, t: list, pe: int, parity: int,
                     b_child: list, rot_gates: int):
    """One reflection R_A (parity 0) or R_B (parity 1), controlled by the
    phase-estimation qubit `pe`.  Node encoding: x_i registers u[i] (offset
    binary, 0 when unassigned) and thermometer t[j] = [level j assigned]."""
    n = P["n"]
    rec = Recorder(sink)
    g = rec
    # active_k: node is at level k (k = n: root).  anchor_k: this basis state
    # lies in the span of D_x for the level-k node x (x itself or one of its children).
    act = al.get(n + 1)
    for k in range(n + 1):
        if k == n:
            g.x(t[n - 1]); g.cx(t[n - 1], act[n]); g.x(t[n - 1])
        elif k == 0:
            g.cx(t[0], act[0])
        else:
            g.x(t[k - 1]); g.ccx(t[k], t[k - 1], act[k]); g.x(t[k - 1])
    anchor_levels = [k for k in range(n + 1) if (n - k) % 2 == parity]
    anc = {}
    for k in anchor_levels:
        a = al.get(1)[0]
        g.cx(act[k], a)
        if k >= 1:
            g.cx(act[k - 1], a)                       # child role
        anc[k] = a
    # mask_j = [level j assigned in the ANCHOR]: drop j = k-1 when in child role
    mask = al.get(n)
    for j in range(n):
        g.cx(t[j], mask[j])
        if (j + 1) in anc:
            g.ccx(anc[j + 1], act[j], mask[j])
    ge, keep, cen = build_predicate(g, al, P, u, mask, with_centres=True)
    # marked = anchor at level 0, alive (not ge), x != 0  (x == 0 check on u == box)
    flat, flips = [], []
    for i in range(n):
        for bb, q in enumerate(u[i]):
            if not (P["box"][i] >> bb) & 1:
                g.x(q); flips.append(q)
            flat.append(q)
    eq, anc_eq = and_ladder(g, al, flat)
    compute_log = list(rec.log)

    # ---------------- diffusion (applied once, never undone).  Three phases so
    # that the per-level diffusions run in parallel: controls, diffuse, uncontrol.
    d = sink
    d.x(ge)                                              # ge now holds `alive`
    ctl = {}
    # phase 1: per-level control bits (only pe / ge are shared: n cycles of fan-out)
    for k in anchor_levels:
        a = anc[k]
        tmp1 = al.get(1)[0]
        d.ccx(pe, a, tmp1)
        if k == 0:
            # complete assignment: D = I if marked (alive & x != 0) else -I
            mk = al.get(1)[0]
            d.x(eq); d.ccx(ge, eq, mk); d.x(eq)          # marked
            # phase -1 on (tmp1 AND not marked): X mk, CZ(tmp1, mk) = H CX H, X mk
            d.x(mk); d.h(mk); d.cx(tmp1, mk); d.h(mk); d.x(mk)
            ctl[k] = (tmp1, None, mk)
            continue
        c = al.get(1)[0]
        d.ccx(tmp1, ge, c)                               # alive anchor: diffuse
        d.x(ge); lf = al.get(1)[0]; d.ccx(tmp1, ge, lf); d.z(lf); d.ccx(tmp1, ge, lf); d.x(ge)
        al.put([lf])                                     # rejected leaf anchor: phase -1
        ctl[k] = (tmp1, c, None)
    # phase 2: diffusion on (flag, child register) of each anchor level
    for k in anchor_levels:
        tmp1, c, _ = ctl[k]
        if c is None:
            continue
        flag, reg = t[k - 1], u[k - 1]
        bch = min(b_child[k - 1], len(reg))
        cst = al.get(len(reg))
        load_const(d, cst, P["box"][k - 1]); _ctrl_add(d, al, c, cst, reg, subtract=True)
        load_const(d, cst, P["box"][k - 1]); al.put(cst)
        if k < n and cen[k - 1]:
            cf = al.get(1)[0]; d.ccx(c, flag, cf)
            _ctrl_add(d, al, cf, cen[k - 1], reg)        # centre = -round(c_{k-1})
            d.ccx(c, flag, cf); al.put([cf])
        for rep in range(2):                             # V^dag, reflect |0,0>, V
            _ctrl_rotation(d, c, flag, rot_gates)
            cf = al.get(1)[0]; d.ccx(c, flag, cf)
            for q in reg[:bch]:
                _ctrl_h(d, cf, q)
            d.ccx(c, flag, cf); al.put([cf])
            if rep == 0:
                tgt = [flag] + reg
                for q in tgt: d.x(q)
                _mcz(d, al, [c] + tgt)
                for q in tgt: d.x(q)
        if k < n and cen[k - 1]:
            cf = al.get(1)[0]; d.ccx(c, flag, cf)
            _ctrl_add(d, al, cf, cen[k - 1], reg, subtract=True)
            d.ccx(c, flag, cf); al.put([cf])
        cst = al.get(len(reg))
        load_const(d, cst, P["box"][k - 1]); _ctrl_add(d, al, c, cst, reg)
        load_const(d, cst, P["box"][k - 1]); al.put(cst)
    # phase 3: release the controls
    for k in anchor_levels:
        tmp1, c, mk = ctl[k]
        if mk is not None:
            d.x(eq); d.ccx(ge, eq, mk); d.x(eq); al.put([mk])
        else:
            d.ccx(tmp1, ge, c); al.put([c])
        d.ccx(pe, anc[k], tmp1); al.put([tmp1])
    d.x(ge)
    # ---------------- uncompute
    for nm, args in reversed(compute_log):
        getattr(sink, nm)(*args)
    al.put(keep + anc_eq + [ge] + mask + list(anc.values()) + act + [q for c_ in cen for q in c_])


def count_walk_step(B, box, R2, rot_gates: int = 200):
    """Exact gate counts and ASAP cycles of one controlled walk step R_B R_A."""
    mu, r = gso(B)
    P = plan_predicate(mu, r, R2, box)
    b_child = child_bits(r, R2)
    sink = CountSink()
    al = Alloc(sink)
    u = [al.get(ki) for ki in P["k"]]
    t = al.get(P["n"])
    pe = al.get(1)[0]
    for parity in (0, 1):
        build_reflection(sink, al, P, u, t, pe, parity, b_child, rot_gates)
    return dict(logical_qubits=al.n, cycles=sink.depth, n_ccx=sink.counts["ccx"],
                n_cx=sink.counts["cx"], n_1q=sink.counts["x"] + sink.counts["h"] + sink.counts["z"],
                n_gates=sum(sink.counts.values()), f=P["f"], g=P["g"], W=P["W"],
                search_qubits=sum(P["k"]), mean_child_bits=float(np.mean(b_child)))
