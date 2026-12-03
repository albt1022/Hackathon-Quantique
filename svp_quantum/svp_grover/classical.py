"""Classical SVP baselines.

1. brute force over the coefficient box (the *same* unstructured search the
   Grover oracle performs) -- compiled C, Gray-code incremental updates;
2. Schnorr-Euchner enumeration (fpylll, no pruning) from the same BKZ-reduced
   basis -- the practical classical exact-SVP solver at these dimensions.
"""
from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from fpylll import GSO, Enumeration, IntegerMatrix

from .lattice import SVPInstance

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "bruteforce.c"
_BIN = _HERE / "_bruteforce_bin"


def _ensure_binary() -> Path:
    if not _BIN.exists() or _BIN.stat().st_mtime < _SRC.stat().st_mtime:
        cc = os.environ.get("CC", "gcc")
        subprocess.run([cc, "-O3", "-march=native", "-o", str(_BIN), str(_SRC)], check=True)
    return _BIN


def bruteforce_scan(B: np.ndarray, box: list[int], R2: int, max_steps: int = 0) -> dict:
    """Run the C scanner.  max_steps = 0 -> full box."""
    n = B.shape[0]
    payload = f"{n} {int(R2)} {int(max_steps)}\n" + " ".join(map(str, box)) + "\n"
    payload += "\n".join(" ".join(map(str, row)) for row in B.tolist()) + "\n"
    out = subprocess.run([str(_ensure_binary())], input=payload, capture_output=True,
                         text=True, check=True).stdout.split()
    steps, hits, first, sec = int(out[0]), int(out[1]), int(out[2]), float(out[3])
    return dict(steps=steps, hits=hits, first_hit=first, seconds=sec,
                ns_per_candidate=1e9 * sec / max(steps, 1))


def bruteforce_throughput(inst: SVPInstance, steps: int = 30_000_000) -> float:
    """Measured ns per candidate for this dimension (box enlarged if too small)."""
    box = [max(c, 3) for c in inst.box_lambda1]        # make sure we can take `steps` steps
    r = bruteforce_scan(inst.basis, box, inst.lambda1_sq, max_steps=steps)
    return r["ns_per_candidate"]


def enumeration_svp(inst: SVPInstance, repeats: int = 3) -> dict:
    """Exact SVP by Schnorr-Euchner enumeration (radius ||b_1||^2, no pruning)."""
    n = inst.n
    best_t, nodes = float("inf"), None
    for _ in range(repeats):
        A = IntegerMatrix.from_matrix(inst.basis.tolist())
        M = GSO.Mat(A)
        t0 = time.perf_counter()
        M.update_gso()
        enum = Enumeration(M, nr_solutions=1)
        sol = enum.enumerate(0, n, float(inst.b1_sq), 0)
        t = time.perf_counter() - t0
        nodes = enum.get_nodes()
        best_t = min(best_t, t)
    x = np.rint(np.array(sol[0][1])).astype(np.int64)
    v = x @ inst.basis
    return dict(seconds=best_t, nodes=int(nodes), norm_sq=int(v @ v),
                ok=int(v @ v) == inst.lambda1_sq)


def expected_bruteforce_candidates(N: float, M: int, mode: str) -> float:
    """threshold: expected # candidates until the first of M marked items in a
    random order, (N+1)/(M+1).  minfind: full scan, N."""
    return (N + 1) / (M + 1) if mode == "threshold" else N


def log2_box(box) -> float:
    return float(sum(math.log2(2 * c + 1) for c in box))
