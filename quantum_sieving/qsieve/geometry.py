"""Geometry on the sphere and popcount (SimHash) filter statistics.

Follows Section 2.5 and Section 5 of Albrecht, Gheorghiu, Postlethwaite, Schanck,
"Estimating quantum speedups for lattice sieves", ASIACRYPT 2020 / ePrint 2019/1161
(AGPS20). Reference values from their doctests are checked in tests/test_geometry.py.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import integrate, special, stats


def C(d: int, theta: float) -> float:
    """Normalised measure of a spherical cap of angle theta on S^{d-1}."""
    if theta <= math.pi / 2:
        return 0.5 * special.betainc((d - 1) / 2, 0.5, math.sin(theta) ** 2)
    return 1.0 - C(d, math.pi - theta)


def log_A_const(d: int) -> float:
    return special.gammaln(d / 2) - special.gammaln((d - 1) / 2) - 0.5 * math.log(math.pi)


def A(d: int, theta: float) -> float:
    """Density of the angle between two uniform points on S^{d-1}."""
    s = math.sin(theta)
    if s <= 0:
        return 0.0
    return math.exp(log_A_const(d) + (d - 2) * math.log(s))


def P_pass(n: int, k: int, theta: float) -> float:
    """P_{k,n}(theta): probability that two vectors at angle theta pass popcount_{k,n}
    (at most k of n random hyperplanes separate them)."""
    return float(stats.binom.cdf(k, n, theta / math.pi))


def P_pass_twosided(n: int, k: int, theta: float) -> float:
    """G6K-style test of both u-v and u+v: pass if wt <= k or wt >= n-k."""
    p = theta / math.pi
    return float(min(1.0, stats.binom.cdf(k, n, p) + stats.binom.sf(n - k - 1, n, p)))


@lru_cache(maxsize=None)
def pf(d: int, n: int, k: int, lb: float = 0.0, ub: float = math.pi) -> float:
    """Pr[popcount passes AND lb <= theta(u,v) <= ub] for u, v uniform on S^{d-1} (eq. 4)."""
    f = lambda t: P_pass(n, k, t) * A(d, t)
    # integrand is sharply peaked near pi/2 for large d: split the range
    pts = sorted({lb, ub, *[x for x in (math.pi / 3, math.pi / 2, 2 * math.pi / 3) if lb < x < ub]})
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        total += integrate.quad(f, a, b, limit=400, epsabs=0, epsrel=1e-10)[0]
    return total


def popcount_rates(d: int, n: int, k: int, theta: float = math.pi / 3) -> dict:
    """False-positive / false-negative rates of popcount_{k,n} as a filter for theta(u,v) <= theta."""
    p_pass = pf(d, n, k)
    p_pass_and_near = pf(d, n, k, 0.0, theta)
    p_near = C(d, theta)
    return dict(
        pass_rate=p_pass,
        near_rate=p_near,
        eta=1.0 - p_pass_and_near / p_near,          # false negative rate
        rho=1.0 - p_pass_and_near / p_pass,          # false positive rate
    )


def nv_list_size(d: int, eta: float = 0.0, theta: float = math.pi / 3) -> float:
    """List-size preserving N for AllPairSearch: ell(k,n) = 2 / ((1-eta) C_d(theta)) (AGPS20 eq. 8)."""
    return 2.0 / ((1.0 - eta) * C(d, theta))


def gaussian_heuristic(log_vol: float, d: int) -> float:
    """GH(L) = (Gamma(d/2+1) vol)^{1/d} / sqrt(pi)."""
    return math.exp((special.gammaln(d / 2 + 1) + log_vol) / d) / math.sqrt(math.pi)


def simhash(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """n-bit SimHash sketches (Charikar) of the rows of X, packed as uint8 bit arrays."""
    return np.packbits((X @ R.T) >= 0, axis=-1)


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def hamming(hx: np.ndarray, hY: np.ndarray) -> np.ndarray:
    """Hamming distances between one packed sketch hx and each row of hY."""
    return _POP8[np.bitwise_xor(hY, hx)].sum(axis=-1)
