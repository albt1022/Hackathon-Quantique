"""Reversible Grover oracle for SVP-as-unstructured-search, built from the
Felis native gate set {X, H, Z, CX, CCX} (no measurement-based tricks, no
T gates: CCX is native on Alice & Bob's logical cat-qubit model).

One generator emits gates to interchangeable *sinks*:

* QiskitSink : a real `QuantumCircuit` (to transpile/run on Felis backends);
* CountSink  : gate counts + ASAP schedule (every native gate = one Felis
               error-correction cycle, gates on disjoint qubits in parallel),
               qubit high-water mark -> used for full-size cost estimates;
* BitSink    : vectorised classical simulation of the reversible part on many
               computational-basis inputs at once -> exact correctness checks.

Oracle (for coefficient box c, basis B, threshold R^2):
  search register  u_i in [0, 2^{k_i}),  x_i = u_i - c_i      (offset binary)
  v_j   = sum_i B_ij x_i            constant-multiply-accumulate (NAF digits,
                                    Cuccaro ripple-carry adders/subtractors)
  |v_j|                              conditional two's-complement negation
  S     = sum_j |v_j|^2              controlled shifted additions
  ge    = [S >= R^2 + 1]             Cuccaro carry chain against a constant
  eq    = [x == 0]                   AND ladder
  phase (-1)^{NOT ge AND NOT eq}     X, X, CZ(=H CX H), X, X
  uncompute everything (all gates self-inverse -> reversed gate list)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------- sinks
class CountSink:
    def __init__(self):
        self.counts = {"x": 0, "h": 0, "z": 0, "cx": 0, "ccx": 0}
        self.ready: dict[int, int] = {}
        self.depth = 0
        self.tof_ready: dict[int, int] = {}
        self.tof_depth = 0

    def _gate(self, name, qs):
        self.counts[name] += 1
        t = max(self.ready.get(q, 0) for q in qs) + 1
        for q in qs:
            self.ready[q] = t
        if t > self.depth:
            self.depth = t
        if name == "ccx":
            tt = max(self.tof_ready.get(q, 0) for q in qs) + 1
            for q in qs:
                self.tof_ready[q] = tt
            self.tof_depth = max(self.tof_depth, tt)
        elif name == "cx":
            tt = max(self.tof_ready.get(q, 0) for q in qs)
            for q in qs:
                self.tof_ready[q] = tt

    def ready_time(self, q):
        return self.ready.get(q, 0)

    def x(self, q): self._gate("x", (q,))
    def h(self, q): self._gate("h", (q,))
    def z(self, q): self._gate("z", (q,))
    def cx(self, c, t): self._gate("cx", (c, t))
    def ccx(self, a, b, t): self._gate("ccx", (a, b, t))


class BitSink:
    """Classical reversible simulation on a batch of basis states."""

    def __init__(self, n_qubits_max: int, batch: int):
        self.bits = np.zeros((n_qubits_max, batch), dtype=bool)

    def ready_time(self, q): return 0
    def x(self, q): self.bits[q] ^= True
    def cx(self, c, t): self.bits[t] ^= self.bits[c]
    def ccx(self, a, b, t): self.bits[t] ^= self.bits[a] & self.bits[b]
    def h(self, q): raise RuntimeError("H is not classical")
    def z(self, q): pass                      # phase only, no effect on bits


class QiskitSink:
    def __init__(self):
        self.ops = []                         # (name, qubits)

    def ready_time(self, q): return 0
    def x(self, q): self.ops.append(("x", (q,)))
    def h(self, q): self.ops.append(("h", (q,)))
    def z(self, q): self.ops.append(("z", (q,)))
    def cx(self, c, t): self.ops.append(("cx", (c, t)))
    def ccx(self, a, b, t): self.ops.append(("ccx", (a, b, t)))

    def to_circuit(self, n_qubits, measure=None):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(n_qubits, len(measure) if measure else 0)
        for name, qs in self.ops:
            getattr(qc, name)(*qs)
        if measure:
            qc.measure(measure, list(range(len(measure))))
        return qc


class Recorder:
    """Records gates so that a block can be replayed in reverse (uncompute)."""

    def __init__(self, sink):
        self.sink, self.log = sink, []

    def ready_time(self, q): return self.sink.ready_time(q)

    def x(self, q): self.log.append(("x", (q,))); self.sink.x(q)
    def cx(self, c, t): self.log.append(("cx", (c, t))); self.sink.cx(c, t)
    def ccx(self, a, b, t): self.log.append(("ccx", (a, b, t))); self.sink.ccx(a, b, t)


# ------------------------------------------------------------- allocator
class Alloc:
    def __init__(self, sink):
        self.sink, self.free, self.n = sink, [], 0

    def get(self, k: int, not_after: int | None = None) -> list[int]:
        """k clean qubits.  With `not_after`, only reuse free qubits that are
        idle by that time (else allocate fresh ones) so that reuse does not
        serialise otherwise-parallel blocks in the ASAP schedule."""
        if k <= 0:
            return []
        self.free.sort(key=lambda q: self.sink.ready_time(q))
        if not_after is None:
            usable = len(self.free)
        else:
            usable = 0
            while usable < len(self.free) and self.sink.ready_time(self.free[usable]) <= not_after:
                usable += 1
        take = min(k, usable)
        out = self.free[:take]
        self.free = self.free[take:]
        while len(out) < k:
            out.append(self.n)
            self.n += 1
        return out

    def put(self, qs):
        self.free.extend(qs)


# ------------------------------------------------------------ arithmetic
def naf(k: int) -> list[tuple[int, int]]:
    """Non-adjacent form: list of (shift, +-1) with k = sum s * 2^shift."""
    out, i = [], 0
    while k:
        if k & 1:
            d = 2 - (k & 3)
            out.append((i, d))
            k -= d
        k >>= 1
        i += 1
    return out


def cuccaro_add(g, al: Alloc, a: list[int], b: list[int]):
    """b <- b + a  (mod 2^len(b)), a restored.  len(a) <= len(b); a zero-extended."""
    n = len(b)
    if n == 0 or len(a) == 0:
        return
    t0 = max(g.ready_time(q) for q in list(a) + list(b))
    ext = al.get(n - len(a), not_after=t0) if len(a) < n else []
    A = list(a[:n]) + ext
    c0 = al.get(1, not_after=t0)[0]
    carries = [c0] + A[:-1]
    for i in range(n):                        # MAJ(c_i, b_i, a_i)
        c, bi, ai = carries[i], b[i], A[i]
        g.cx(ai, bi); g.cx(ai, c); g.ccx(c, bi, ai)
    for i in reversed(range(n)):              # UMA(c_i, b_i, a_i)
        c, bi, ai = carries[i], b[i], A[i]
        g.ccx(c, bi, ai); g.cx(ai, c); g.cx(c, bi)
    al.put(ext + [c0])


def cuccaro_sub(g, al, a, b):
    """b <- b - a  (mod 2^len(b)) via b - a = ~(~b + a)."""
    for q in b: g.x(q)
    cuccaro_add(g, al, a, b)
    for q in b: g.x(q)


def load_const(g, reg, value):
    w = len(reg)
    value %= (1 << w)
    for i in range(w):
        if (value >> i) & 1:
            g.x(reg[i])


def carry_chain_ge(g, al, b: list[int], K: int) -> tuple[int, list[int]]:
    """Leaves [b >= K] in the returned qubit (MAJ chain only; undone by the
    global uncompute).  Returns (flag_qubit, ancillas_to_keep)."""
    W = len(b)
    if K <= 0:
        f = al.get(1)[0]; g.x(f); return f, [f]
    if K >= (1 << W):
        f = al.get(1)[0]; return f, [f]
    A = al.get(W)
    load_const(g, A, (1 << W) - K)
    c0 = al.get(1)[0]
    carries = [c0] + A[:-1]
    for i in range(W):
        c, bi, ai = carries[i], b[i], A[i]
        g.cx(ai, bi); g.cx(ai, c); g.ccx(c, bi, ai)
    return A[-1], A + [c0]


def and_ladder(g, al, qs: list[int]) -> tuple[int, list[int]]:
    """Returns a qubit holding AND(qs) (kept until global uncompute)."""
    if len(qs) == 1:
        f = al.get(1)[0]; g.cx(qs[0], f); return f, [f]
    anc = al.get(len(qs) - 1)
    g.ccx(qs[0], qs[1], anc[0])
    for i in range(2, len(qs)):
        g.ccx(qs[i], anc[i - 2], anc[i - 1])
    return anc[-1], anc


# ---------------------------------------------------------------- oracle
@dataclass
class OracleLayout:
    n: int
    k: list                 # qubits per coordinate
    c: list                 # box half-widths
    u: list                 # search registers (LSB first)
    search_qubits: list     # flat list (measurement order: coordinate 0 first)
    w_v: list               # width of v_j registers
    W: int                  # width of the squared-norm accumulator
    R2: int


def _bits(x: int) -> int:
    return max(1, int(x).bit_length())


def plan_layout(B: np.ndarray, box: list[int], R2: int) -> dict:
    n = B.shape[0]
    k = [math.ceil(math.log2(2 * ci + 1)) if ci > 0 else 0 for ci in box]
    xmax = [max(ci, (1 << ki) - 1 - ci) if ki > 0 else 0 for ci, ki in zip(box, k)]
    vmax = [int(sum(abs(int(B[i, j])) * xmax[i] for i in range(n))) for j in range(n)]
    w_v = [_bits(vm) + 1 for vm in vmax]               # + sign bit
    W = _bits(sum(vm * vm for vm in vmax))
    W = max(W, _bits(R2 + 1))
    return dict(k=k, xmax=xmax, vmax=vmax, w_v=w_v, W=W)


def build_oracle_compute(g, al: Alloc, B: np.ndarray, box: list[int], R2: int, u: list[list[int]]):
    """Emits the compute half.  Returns (ge_qubit, eq_qubit, scratch_qubits)."""
    n = B.shape[0]
    P = plan_layout(B, box, R2)
    k, w_v, W = P["k"], P["w_v"], P["W"]
    keep = []

    # v_j = sum_i B_ij (u_i - c_i)
    v = []
    for j in range(n):
        vj = al.get(w_v[j])
        load_const(g, vj, -int(sum(int(B[i, j]) * box[i] for i in range(n))))
        v.append(vj)
        keep += vj
    # diagonal ordering i = (j + s) mod n spreads reads of u_i over time
    for s in range(n):
        for j in range(n):
            i = (j + s) % n
            if k[i] == 0 or B[i, j] == 0:
                continue
            for shift, sgn in naf(int(B[i, j])):
                if shift >= w_v[j]:
                    continue
                (cuccaro_add if sgn > 0 else cuccaro_sub)(g, al, u[i], v[j][shift:])

    # |v_j| in place (sign bit kept, magnitude in low bits), then |v_j|^2 into
    # its own register (all j in parallel), then a binary adder tree -> S.
    sq_regs, sq_bits = [], []
    for j in range(n):
        vj = v[j]
        sgn, mag = vj[-1], vj[:-1]
        for q in mag:
            g.cx(sgn, q)
        cuccaro_add(g, al, [sgn], mag)
        m = len(mag)
        wq = min(W, 2 * m)
        Sq = al.get(wq)
        keep += Sq
        for t in range(m):
            if t >= wq:
                break
            t0 = max(g.ready_time(q) for q in mag)
            ct = al.get(1, not_after=t0)[0]
            tmp = al.get(m, not_after=t0)
            g.cx(mag[t], ct)
            for i in range(m):
                g.ccx(ct, mag[i], tmp[i])
            cuccaro_add(g, al, tmp[: max(0, min(m, wq - t))], Sq[t:])
            for i in range(m):
                g.ccx(ct, mag[i], tmp[i])
            g.cx(mag[t], ct)
            al.put(tmp + [ct])
        sq_regs.append(Sq)
        sq_bits.append(wq)
    # adder tree: widen the receiving register by one bit per level
    while len(sq_regs) > 1:
        nxt, nbits = [], []
        for a in range(0, len(sq_regs) - 1, 2):
            A, Bq = sq_regs[a], sq_regs[a + 1]
            wa, wb = sq_bits[a], sq_bits[a + 1]
            wr = min(W, max(wa, wb) + 1)
            if len(Bq) < wr:
                ext = al.get(wr - len(Bq)); keep += ext; Bq = Bq + ext
            cuccaro_add(g, al, A[:min(len(A), wr)], Bq[:wr])
            nxt.append(Bq); nbits.append(wr)
        if len(sq_regs) % 2:
            nxt.append(sq_regs[-1]); nbits.append(sq_bits[-1])
        sq_regs, sq_bits = nxt, nbits
    S = sq_regs[0]
    if len(S) < W:
        ext = al.get(W - len(S)); keep += ext; S = S + ext
    S = S[:W]

    ge, anc_ge = carry_chain_ge(g, al, S, R2 + 1)
    keep += anc_ge

    # eq = [u == c]  (x == 0)
    flat = []
    for i in range(n):
        for b in range(k[i]):
            if not (box[i] >> b) & 1:
                g.x(u[i][b])
            flat.append(u[i][b])
    eq, anc_eq = and_ladder(g, al, flat)
    keep += anc_eq
    return ge, eq, keep, P


def phase_mark(sink, ge, eq):
    """(-1) if (not ge) and (not eq):  X X CZ X X, CZ = H CX H."""
    sink.x(ge); sink.x(eq)
    sink.h(eq); sink.cx(ge, eq); sink.h(eq)
    sink.x(ge); sink.x(eq)


def diffusion(sink, al: Alloc, qs: list[int]):
    """2|s><s| - I on the search register (up to global phase)."""
    for q in qs: sink.h(q)
    for q in qs: sink.x(q)
    if len(qs) == 1:
        sink.z(qs[0])
    elif len(qs) == 2:
        sink.h(qs[1]); sink.cx(qs[0], qs[1]); sink.h(qs[1])
    else:
        anc = al.get(len(qs) - 2)
        rec = Recorder(sink)
        rec.ccx(qs[0], qs[1], anc[0])
        for i in range(2, len(qs) - 1):
            rec.ccx(qs[i], anc[i - 2], anc[i - 1])
        last = qs[-1]
        sink.h(last); sink.cx(anc[-1], last); sink.h(last)
        for name, a in reversed(rec.log):
            getattr(sink, name)(*a)
        al.put(anc)
    for q in qs: sink.x(q)
    for q in qs: sink.h(q)


def grover_iteration(sink, al: Alloc, B, box, R2, u):
    rec = Recorder(sink)
    ge, eq, keep, P = build_oracle_compute(rec, al, B, box, R2, u)
    phase_mark(sink, ge, eq)
    for name, a in reversed(rec.log):
        getattr(sink, name)(*a)
    al.put(keep)
    flat = [q for reg in u for q in reg]
    diffusion(sink, al, flat)
    return P


def alloc_search(al: Alloc, k: list[int]) -> list[list[int]]:
    return [al.get(ki) for ki in k]


# ------------------------------------------------------------ front-ends
def count_iteration(B, box, R2) -> dict:
    """Exact gate counts / ASAP cycles of ONE Grover iteration (oracle + diffusion)."""
    sink = CountSink()
    al = Alloc(sink)
    P = plan_layout(B, box, R2)
    u = alloc_search(al, P["k"])
    grover_iteration(sink, al, B, box, R2, u)
    # oracle-only numbers too
    s2 = CountSink(); al2 = Alloc(s2); u2 = alloc_search(al2, P["k"])
    rec = Recorder(s2)
    ge, eq, keep, _ = build_oracle_compute(rec, al2, B, box, R2, u2)
    return dict(
        search_qubits=sum(P["k"]), logical_qubits=al.n,
        cycles=sink.depth, toffoli_depth=sink.tof_depth,
        n_ccx=sink.counts["ccx"], n_cx=sink.counts["cx"],
        n_1q=sink.counts["x"] + sink.counts["h"] + sink.counts["z"],
        n_gates=sum(sink.counts.values()),
        compute_ccx=s2.counts["ccx"], compute_cycles=s2.depth,
        w_v_max=max(P["w_v"]), W=P["W"],
    )


def verify_oracle(B, box, R2, n_samples: int = 4096, rng=None, extra_x=()) -> dict:
    """Run the compute half classically on basis states; compare the mark bit
    with ||xB||^2 <= R2 and x != 0.  Exhaustive when the register is small."""
    rng = np.random.default_rng(rng)
    P = plan_layout(B, box, R2)
    k = P["k"]
    m = sum(k)
    # dry run to learn the qubit count
    cs = CountSink(); al = Alloc(cs); u = alloc_search(al, k)
    build_oracle_compute(cs, al, B, box, R2, u)
    nq = al.n
    if m <= 16:
        idx = np.arange(1 << m, dtype=np.int64)
    else:
        idx = rng.integers(0, 1 << min(m, 62), size=n_samples, dtype=np.int64)
    U = []                                   # per coordinate u_i values
    off = 0
    for ki in k:
        U.append((idx >> off) & ((1 << ki) - 1) if ki else np.zeros_like(idx))
        off += ki
    X = np.stack([U[i] - box[i] if k[i] else np.zeros_like(idx) for i in range(len(k))], 1)
    if extra_x:
        ex = np.array(extra_x, dtype=np.int64)
        X = np.vstack([X, ex])
        U = [np.concatenate([U[i], ex[:, i] + box[i]]) for i in range(len(k))]
    batch = X.shape[0]
    sink = BitSink(nq, batch)
    al = Alloc(sink)
    u = alloc_search(al, k)
    for i, reg in enumerate(u):
        for b, q in enumerate(reg):
            sink.bits[q] = ((U[i] >> b) & 1).astype(bool)
    rec = Recorder(sink)
    ge, eq, keep, _ = build_oracle_compute(rec, al, B, box, R2, u)
    marked_circ = (~sink.bits[ge]) & (~sink.bits[eq])
    V = X @ B.astype(np.int64)
    norm = np.einsum("ij,ij->i", V, V)
    marked_true = (norm <= R2) & (np.abs(X).sum(1) > 0)
    # check uncompute restores everything
    for name, a in reversed(rec.log):
        getattr(sink, name)(*a)
    search_set = {q for reg in u for q in reg}
    anc_clean = not any(sink.bits[q].any() for q in range(nq) if q not in search_set)
    return dict(n_checked=int(batch), n_marked=int(marked_true.sum()),
                mismatches=int((marked_circ != marked_true).sum()),
                ancillas_restored=bool(anc_clean), logical_qubits=nq)


def build_grover_circuit(B, box, R2, iterations: int):
    """Full Qiskit circuit: H^m, iterations x (oracle + diffusion), measure search register."""
    sink = QiskitSink()
    al = Alloc(sink)
    P = plan_layout(B, box, R2)
    u = alloc_search(al, P["k"])
    flat = [q for reg in u for q in reg]
    for q in flat:
        sink.h(q)
    for _ in range(iterations):
        grover_iteration(sink, al, B, box, R2, u)
    qc = sink.to_circuit(al.n, measure=flat)
    return qc, P, u


def decode(bitstring: str, k: list[int], box: list[int]) -> list[int]:
    """Qiskit bitstring (clbit 0 rightmost) -> coefficient vector x."""
    bits = bitstring[::-1]
    x, off = [], 0
    for ki, ci in zip(k, box):
        ui = int(bits[off: off + ki][::-1], 2) if ki else 0
        x.append(ui - ci if ki else 0)
        off += ki
    return x


def grover_iterations(N_pad: float, M: int) -> tuple[int, float]:
    """Optimal iteration count and success probability for M marked of N."""
    theta = math.asin(math.sqrt(M / N_pad))
    kopt = max(0, math.floor(math.pi / (4 * theta)))
    return kopt, math.sin((2 * kopt + 1) * theta) ** 2
