"""Independent positive static routing diagnostic (NumPy/SciPy only).

This is a privileged comparator, not a blind or hemodynamic estimator.
A known continuous A is used to reconstruct the effective continuous input.
Coefficients are [source, target, lag].
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import nnls

from neurocircuit.synthetic.mechanism_world import World


def fit_positive_known_A(w: World, n_train: int, *, burn: int | None = None) -> np.ndarray:
    """Fit a nonnegative lag kernel on training neural states, with true A.

    No test neural samples, true pathway weights or true lag are used here.
    Since the known-A inverse integral transforms residuals, NNLS minimizes
    continuous input residuals rather than the raw discrete transition MSE.
    """
    if not 1 <= n_train < len(w.x):
        raise ValueError("need separate nonempty training and test runs")
    x = w.x[:n_train]
    L = len(w.lag_seconds)
    burn = max(L-1, w.hrf.shape[1]-1) if burn is None else burn
    if not L-1 <= burn < x.shape[-1]-1:
        raise ValueError("invalid burn")
    t = np.arange(burn, x.shape[-1]-1)
    ad = expm(w.A_c * w.tr)
    integral = np.linalg.solve(w.A_c, ad - np.eye(len(ad)))
    raw = np.linalg.solve(integral, x[:, :, t+1] - np.einsum("ij,bjt->bit", ad, x[:, :, t]))
    C = np.zeros_like(w.effective)
    for j in range(C.shape[1]):
        src = np.flatnonzero(w.route_mask[:, j])
        if len(src):
            X = np.stack([x[:, i, t-l].reshape(-1) for i in src for l in range(L)], axis=1)
            beta, _ = nnls(X, raw[:, j].reshape(-1))
            C[src, j] = beta.reshape(len(src), L)
    return C


def factor_effective_kernel(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return target total input gain and normalized relative routing.

    This is a scale convention, NOT identification of biological receptivity.
    """
    if C.ndim != 3 or C.shape[0] != C.shape[1] or np.any(C < 0):
        raise ValueError("expected nonnegative [source,target,lag]")
    gain = C.sum((0, 2))
    q = np.divide(C, gain[None, :, None], out=np.zeros_like(C),
                  where=gain[None, :, None] > 0)
    return gain, q


def static_prediction(w: World, C: np.ndarray, A: np.ndarray, x: np.ndarray,
                      burn: int) -> np.ndarray:
    """Independent discrete transition from a static continuous lag kernel."""
    if C.shape != w.effective.shape or A.shape != w.A_c.shape:
        raise ValueError("matrix shape mismatch")
    t = np.arange(burn, x.shape[-1]-1)
    ad = expm(A * w.tr)
    integral = np.linalg.solve(A, ad - np.eye(len(ad)))
    hist = np.stack([x[:, :, t-l] for l in range(C.shape[-1])], axis=-1)
    u = np.einsum("ijl,bitl->bjt", C, hist)
    return np.einsum("ij,bjt->bit", ad, x[:, :, t]) + np.einsum("ij,bjt->bit", integral, u)
