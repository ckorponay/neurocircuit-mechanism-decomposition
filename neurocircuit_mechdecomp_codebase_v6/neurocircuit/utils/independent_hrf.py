"""Exact conditional forecasts for independent stationary latent AR(1) + HRF.

No between-parcel coupling, shared latent factors, or target-future samples.
Parameters must be obtained independently of the target observation window.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded


def conditional_mean(y, h, rho, q, r):
    """Single parcel: x_t = rho*x_(t-1) + N(0,q), y = Hx + N(0,r).

    Stationary prior x_0 ~ N(0,q/(1-rho**2)); causal finite convolution H,
    with zeros before t=0, matching the NMD observation convention. The
    posterior precision is banded and solved exactly in float64.
    """
    y, h = np.asarray(y, dtype=np.float64), np.asarray(h, dtype=np.float64)
    if (y.ndim != 1 or h.ndim != 1 or len(y) < 2 or not len(h)
            or not np.isfinite(y).all() or not np.isfinite(h).all()
            or not np.isfinite([rho, q, r]).all() or abs(rho) >= 1
            or q <= 0 or r <= 0 or not np.any(h)):
        raise ValueError("Invalid independent-HRF inputs")
    t = len(y)
    # No HRF coefficient beyond the observed prefix contributes to H.
    h = h[:t]
    k = len(h)
    # Lower band format: bands[d,j] stores precision[j+d,j].
    bands = np.zeros((max(2, k), t))
    for d in range(k):
        products = np.cumsum(h[:k-d] * h[d:])
        counts = np.minimum(k-d, t-d-np.arange(t-d))
        bands[d, :t-d] = products[counts-1] / r
    # Stationary initial prior + all AR(1) transitions.
    bands[0] += 1/q
    bands[0, 1:-1] += rho*rho/q
    bands[1, :-1] -= rho/q
    rhs = np.correlate(y, h, mode="full")[k-1:k-1+t] / r
    return solveh_banded(bands, rhs, lower=True, check_finite=True)


def forecast(y, h, rho, q, r, steps):
    """Return BOLD forecast [parcel, horizon] from an observed prefix only."""
    y, h = np.asarray(y, dtype=np.float64), np.asarray(h, dtype=np.float64)
    rho, q, r = (np.asarray(a, dtype=np.float64) for a in (rho, q, r))
    if (y.ndim != 2 or h.ndim != 2 or y.shape[0] != h.shape[0]
            or any(a.shape != (y.shape[0],) for a in (rho,q,r)) or steps < 1):
        raise ValueError("Expected parcel-by-time arrays and per-parcel parameters")
    result = np.empty((y.shape[0], steps), dtype=np.float64)
    for i in range(y.shape[0]):
        x = conditional_mean(y[i], h[i], rho[i], q[i], r[i])
        future = x[-1] * rho[i] ** np.arange(1, steps+1)
        full = np.concatenate((x, future))
        result[i] = np.convolve(full, h[i], mode="full")[len(x):len(full)]
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite HRF forecast")
    return result
