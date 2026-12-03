"""Instrumented Gauss sieve (Micciancio–Voulgaris 2010) with pluggable search backend.

Every pair-reduction search the sieve performs is materialised as an `Instance`
(boolean masks over the current list). The *driving* backend decides the trajectory;
all other backends are evaluated on the very same instance ("shadow" costs), so the
classical and quantum costs are compared on identical inputs with the same success
metric (exact SVP: a vector of squared norm lambda_1^2 is in the list).

Two kinds of searches occur (both are what Grover replaces):
  'reduce_v'  : find ONE w in L with |v -+ w| < |v|        (2|<v,w>| > |w|^2)
  'reduce_L'  : find ALL w in L, |w| > |v|, with |w -+ v| < |w|   (2|<v,w>| > |v|^2)
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .geometry import simhash, hamming, P_pass_twosided
from .lattice import LatticeInstance, Sampler
from .search import BACKENDS, Instance, Cost, find_all, classical_scan_expected

COST_FIELDS = ("ip", "pc", "G", "Gg", "Rfg", "measurements")


@dataclass
class SieveResult:
    d: int
    seed: int
    driver: str
    success: bool
    shortest_sq: int
    lambda1_sq: int | None
    list_size_final: int
    list_size_max: int
    samples: int
    collisions: int
    n_searches: dict
    costs: dict            # backend -> {field: total}
    false_negatives: dict  # backend -> count of searches with missed solutions
    wall_time: float
    search_log: list = field(default_factory=list)   # optional per-search records


class GaussSieve:
    def __init__(self, inst: LatticeInstance, driver: str = "classical", seed: int = 0,
                 shadows: tuple[str, ...] = tuple(BACKENDS), simhash_bits: int = 128,
                 simhash_k: int | None = None, log_searches: bool = False,
                 max_collisions: int | None = None, max_samples: int | None = None):
        assert driver in BACKENDS
        self.inst, self.driver = inst, driver
        self.rng = np.random.default_rng(seed)
        self.shadow_rng = np.random.default_rng(seed + 10_000)
        self.sample = Sampler(inst, self.rng)
        self.shadows = tuple(s for s in shadows if s != driver)
        self.n_bits = simhash_bits
        self.k = simhash_k if simhash_k is not None else int(round(0.34 * simhash_bits))
        self.R = np.random.default_rng(seed + 777).standard_normal((simhash_bits, inst.d))
        self.log_searches = log_searches
        d = inst.d
        self.max_collisions = max_collisions or max(200, int(0.6 * 2 ** (0.21 * d + 3)))
        self.max_samples = max_samples or int(40 * 2 ** (0.21 * d + 3)) + 5000
        # list state
        self.L = np.zeros((0, d), dtype=np.int64)
        self.Ln = np.zeros(0, dtype=np.int64)
        self.Lh = np.zeros((0, simhash_bits // 8), dtype=np.uint8)

    # ---------------------------------------------------------------- bookkeeping
    def _instance(self, v, vn, kind):
        dots = self.L @ v
        if kind == "reduce_v":
            marked = 2 * np.abs(dots) > self.Ln
            marked &= ~((np.abs(dots) == vn) & (self.Ln == vn))     # w = +-v gives 0: treat separately
        else:
            marked = (2 * np.abs(dots) > vn) & (self.Ln > vn)
        hv = simhash(v[None, :].astype(float), self.R)[0]
        ham = hamming(hv, self.Lh)
        passes = (ham <= self.k) | (ham >= self.n_bits - self.k)
        return Instance(marked, passes), dots

    def _run_search(self, inst: Instance, kind: str):
        costs, fns = self.costs, self.fn
        self.n_searches[kind] += 1
        rec = dict(kind=kind, N=inst.N, M=inst.M, G=int(inst.passes.sum()), FG=int((inst.passes & inst.marked).sum()))
        if kind == "reduce_v":
            res, c = BACKENDS[self.driver](inst, self.rng)
        else:
            res, c = find_all(BACKENDS[self.driver], inst, self.rng)
        self._acc(self.driver, c, rec)
        for s in self.shadows:
            if kind == "reduce_v":
                _, cs = BACKENDS[s](inst, self.shadow_rng)
            else:
                _, cs = find_all(BACKENDS[s], inst, self.shadow_rng)
            self._acc(s, cs, rec)
        if self.log_searches:
            self.search_log.append(rec)
        return res

    def _acc(self, name, c: Cost, rec):
        for f in COST_FIELDS:
            self.costs[name][f] += getattr(c, f)
        if c.false_negative:
            self.fn[name] += 1
        rec[name] = {f: getattr(c, f) for f in ("ip", "pc", "G", "Gg", "Rfg")}

    # ---------------------------------------------------------------- main loop
    def run(self) -> SieveResult:
        t0 = time.time()
        inst = self.inst
        target = inst.lambda1_sq if inst.lambda1_sq is not None else (1.05 * inst.gh) ** 2
        self.costs = defaultdict(lambda: defaultdict(float))
        self.fn = defaultdict(int)
        self.n_searches = defaultdict(int)
        self.search_log = []
        stack: list[np.ndarray] = []
        collisions = samples = 0
        list_max = 0
        best = None
        while collisions < self.max_collisions and samples < self.max_samples:
            if stack:
                v = stack.pop()
            else:
                v = self.sample()
                samples += 1
            vn = int(v @ v)
            # ---- reduce v by the list (repeated single-solution searches)
            while self.L.shape[0]:
                I, dots = self._instance(v, vn, "reduce_v")
                i = self._run_search(I, "reduce_v")
                if i is None:
                    break
                s = 1 if dots[i] > 0 else -1
                v = v - s * self.L[i]
                vn = int(v @ v)
                if vn == 0:
                    break
            if vn == 0:
                collisions += 1
                continue
            # ---- reduce the list by v (find-all search)
            if self.L.shape[0]:
                I, dots = self._instance(v, vn, "reduce_L")
                found = self._run_search(I, "reduce_L")
                if found:
                    found = np.array(sorted(found))
                    for i in found:
                        s = 1 if dots[i] > 0 else -1
                        w = self.L[i] - s * v
                        if w.any():
                            stack.append(w)
                        else:
                            collisions += 1
                    keep = np.ones(self.L.shape[0], bool)
                    keep[found] = False
                    self.L, self.Ln, self.Lh = self.L[keep], self.Ln[keep], self.Lh[keep]
            # ---- insert
            self.L = np.vstack([self.L, v])
            self.Ln = np.append(self.Ln, vn)
            self.Lh = np.vstack([self.Lh, simhash(v[None, :].astype(float), self.R)])
            list_max = max(list_max, self.L.shape[0])
            if best is None or vn < best:
                best = vn
            if best <= target:
                break
        success = best is not None and best <= target
        return SieveResult(
            d=inst.d, seed=inst.seed, driver=self.driver, success=bool(success),
            shortest_sq=int(best) if best is not None else -1, lambda1_sq=inst.lambda1_sq,
            list_size_final=int(self.L.shape[0]), list_size_max=list_max, samples=samples,
            collisions=collisions, n_searches=dict(self.n_searches),
            costs={k: dict(v) for k, v in self.costs.items()}, false_negatives=dict(self.fn),
            wall_time=time.time() - t0, search_log=self.search_log,
        )
