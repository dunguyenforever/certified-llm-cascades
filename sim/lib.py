"""Shared code for the CPU simulations of Idea 57 (certified cascade plans).
All data are SYNTHETIC. Nothing here calls a language model."""
import numpy as np
from scipy.stats import beta as beta_dist

def bet_lower_reject(Z, zmin, alpha, c=0.5):
    """One-sided betting test of H0: E[Z] <= 0 (Waudby-Smith and Ramdas style plug-in bets).
    Z: array (n, K) of i.i.d. observations in [zmin, zmax], zmin<0. Returns bool (K,) : reject at level alpha
    (anytime valid: reject if the wealth ever reaches 1/alpha)."""
    n, K = Z.shape
    logK = np.zeros(K); best = np.full(K, -np.inf)
    s1 = np.zeros(K); s2 = np.zeros(K)
    cap = c / abs(zmin)
    thr = np.log(1.0 / alpha)
    for t in range(1, n + 1):
        mu = (0.0 + s1) / (t)            # predictable mean (prior mass 0 at t=1)
        var = (0.25 + s2) / (t)
        lam = np.sqrt(2 * thr / (var * t * np.log(1 + t)))
        lam = np.minimum(lam, cap)
        x = Z[t - 1]
        logK += np.log1p(lam * x)
        best = np.maximum(best, logK)
        s1 += x
        s2 += (x - s1 / t) ** 2
    return best >= thr

def hoeffding_lower_reject(Z, zmin, zmax, alpha):
    n = Z.shape[0]
    lb = Z.mean(0) - (zmax - zmin) * np.sqrt(np.log(1 / alpha) / (2 * n))
    return lb > 0
