"""Signed-excess statistics (Proposition 4.1) and one-sided tests of H0: E[Z] <= 0 (Section 4.2).

For a plan, z_R(x) = 1[x in Y*] (1[x in Yhat] - tau_R) and z_P(x) = 1[x in Yhat] (1[x in Y*] - tau_P).
Recall >= tau_R iff mean z_R >= 0, and precision >= tau_P iff mean z_P >= 0. Rejecting H0 certifies the target.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def signed_excess(kept: np.ndarray, y: np.ndarray, tau_r: float, tau_p: float) -> Tuple[np.ndarray, np.ndarray]:
    """kept: (n, K) 0/1 membership in Yhat for K plans; y: (n,) membership in Y*. Returns z_R, z_P of shape (n, K)."""
    k = np.asarray(kept, float)
    yy = np.asarray(y, float).reshape(-1, 1)
    return yy * (k - tau_r), k * (yy - tau_p)


def sampling_weights(q: Optional[np.ndarray], idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weights for units drawn with probability q (Section 4.1).
    Returns (w_test, w_ht): w_test = q_min / q(x) in (0, 1], which keeps the sign of the mean and the range of z
    (use it in the tests); w_ht = 1 / q(x), Horvitz-Thompson weights for plug-in estimates.
    q=None means uniform sampling: both weights are 1."""
    if q is None:
        one = np.ones(len(idx))
        return one, one
    q = np.asarray(q, float)
    return q.min() / q[idx], 1.0 / q[idx]


def betting_reject(Z: np.ndarray, zmin: float, alpha, c: float = 0.5, return_wealth: bool = False):
    """Anytime-valid betting test of H0: E[Z] <= 0 for each column of Z (Theorem 4.2).

    Z: (n, K) i.i.d. rows with values >= zmin (zmin < 0). Bets lambda_t in [0, c/|zmin|] are predictable plug-in
    bets in the style of Waudby-Smith and Ramdas: lambda_t = min(c/|zmin|, sqrt(2 ln(1/alpha) / (var_{t-1} t ln(1+t)))).
    Rejects column k if the wealth prod_t (1 + lambda_t Z_tk) ever reaches 1/alpha.
    alpha may be a scalar or a (K,) array. Returns a bool (K,) array (and the final log-wealth if asked;
    exp(final log-wealth) is an e-value)."""
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    n, K = Z.shape
    if zmin >= 0:
        raise ValueError("zmin must be negative")
    if Z.size and Z.min() < zmin - 1e-12:
        raise ValueError("observation below zmin: the bet cap would not keep the wealth positive")
    thr = np.log(1.0 / np.broadcast_to(np.asarray(alpha, float), (K,)))
    cap = c / abs(zmin)
    logw = np.zeros(K); best = np.zeros(K)
    s1 = np.zeros(K); s2 = np.zeros(K)
    for t in range(1, n + 1):
        var = (0.25 + s2) / t                      # regularized running variance from Z_1..Z_{t-1}
        lam = np.minimum(np.sqrt(2 * thr / (var * t * np.log1p(t))), cap)
        x = Z[t - 1]
        logw += np.log1p(lam * x)
        np.maximum(best, logw, out=best)
        s1 += x
        s2 += (x - s1 / t) ** 2
    rej = best >= thr - 1e-12
    return (rej, logw) if return_wealth else rej


def hoeffding_reject(Z: np.ndarray, zmin: float, zmax: float, alpha) -> np.ndarray:
    """Fixed-n Hoeffding lower bound > 0 (ablation)."""
    Z = np.asarray(Z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    n = Z.shape[0]
    a = np.asarray(alpha, float)
    lb = Z.mean(0) - (zmax - zmin) * np.sqrt(np.log(1 / a) / (2 * n))
    return lb > 0


def eb_reject(Z: np.ndarray, zmin: float, zmax: float, alpha) -> np.ndarray:
    """Fixed-n empirical Bernstein lower bound (Maurer and Pontil, Thm 4) > 0 (ablation)."""
    Z = np.asarray(Z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    n = Z.shape[0]
    if n < 2:
        return np.zeros(Z.shape[1], bool)
    a = np.asarray(alpha, float)
    R = zmax - zmin
    v = Z.var(0, ddof=1)
    L = np.log(2 / a)
    lb = Z.mean(0) - np.sqrt(2 * v * L / n) - 7 * R * L / (3 * (n - 1))
    return lb > 0


TESTS = {"betting": "betting", "hoeffding": "hoeffding", "eb": "eb"}


def reject(Z: np.ndarray, zmin: float, zmax: float, alpha, test: str = "betting") -> np.ndarray:
    if test == "betting":
        return betting_reject(Z, zmin, alpha)
    if test == "hoeffding":
        return hoeffding_reject(Z, zmin, zmax, alpha)
    if test == "eb":
        return eb_reject(Z, zmin, zmax, alpha)
    raise ValueError(test)


class BettingTest:
    """Streaming form of betting_reject for anytime labeling (Section 4.6): feed one row of Z at a time.
    `rejected` latches once the wealth has reached 1/alpha."""

    def __init__(self, K: int, zmin: float, alpha, c: float = 0.5):
        self.thr = np.log(1.0 / np.broadcast_to(np.asarray(alpha, float), (K,)))
        self.cap = c / abs(zmin)
        self.zmin = zmin
        self.t = 0
        self.logw = np.zeros(K); self.s1 = np.zeros(K); self.s2 = np.zeros(K)
        self.rejected = np.zeros(K, bool)

    def update(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, float)
        if z.min() < self.zmin - 1e-12:
            raise ValueError("observation below zmin")
        self.t += 1
        t = self.t
        var = (0.25 + self.s2) / t
        lam = np.minimum(np.sqrt(2 * self.thr / (var * t * np.log1p(t))), self.cap)
        self.logw += np.log1p(lam * z)
        self.rejected |= self.logw >= self.thr - 1e-12
        self.s1 += z
        self.s2 += (z - self.s1 / t) ** 2
        return self.rejected
