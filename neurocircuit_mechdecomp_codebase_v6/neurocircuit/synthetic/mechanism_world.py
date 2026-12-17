"""Independent, small, stochastic ground-truth circuit (NumPy/SciPy only).

Graph/coefficients: [source, target, lag], A: [target, source].
Lag zero = current state; ZOH input at t produces state t+1.
No model code, attention, or learned HRFs are used to generate observations.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm

SCENARIOS = ("baseline", "null", "source", "pathway", "receiver", "lag",
             "vascular", "recurrent", "scale_alias")
N_REGIONS = 8
SOURCE, TARGET, OTHER_SOURCE = 0, 4, 1


@dataclass
class World:
    scenario: str
    tr: float
    lag_seconds: np.ndarray
    route_mask: np.ndarray
    dynamics_mask: np.ndarray
    A_c: np.ndarray
    B_c: np.ndarray             # normalized-route gain convention
    efficacy: np.ndarray        # absolute pathway factor used by simulator
    receptivity: np.ndarray     # separate factor, generally not identifiable
    routing: np.ndarray         # normalized [source,target,lag]
    effective: np.ndarray       # actual [source,target,lag] coefficients
    x: np.ndarray               # [run,region,time]
    y: np.ndarray
    hrf: np.ndarray
    systemic: np.ndarray        # [run,time]
    delay: np.ndarray
    amplitude: np.ndarray
    neural_bold: np.ndarray
    vascular_bold: np.ndarray
    innovation_sd: np.ndarray


def _impulse_hrf(tr: float, offsets: np.ndarray) -> np.ndarray:
    """Simple normalized delayed gamma-like kernel, not a fitted rsHRF."""
    t = np.arange(int(np.ceil(22 / tr)) + 1) * tr
    z = np.maximum(t[None, :] - offsets[:, None], 0)
    h = z**3 * np.exp(-z / 1.5)
    return h / h.sum(axis=1, keepdims=True)


def _convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for b in range(x.shape[0]):
        for i in range(x.shape[1]):
            out[b, i] = np.convolve(x[b, i], h[i], mode="full")[:x.shape[2]]
    return out


def _vascular(s: np.ndarray, delay: np.ndarray, amp: np.ndarray, tr: float) -> np.ndarray:
    t = np.arange(s.shape[1])
    return np.stack([
        np.stack([a * np.interp(t - d / tr, np.r_[-1, t, len(t)], np.r_[0., row, 0.],
                               left=0., right=0.)
                  for d, a in zip(delay, amp)])
        for row in s
    ])


def generate(scenario: str = "baseline", *, seed: int = 0, runs: int = 6,
             frames: int = 192, tr: float = 1., process_noise: float = .06,
             observation_noise: float = .03) -> World:
    """Paired random draws across scenarios; independent draws across runs.

    Four independently excited source nodes, four receiving nodes, a sparse
    recurrent receiver loop, two incoming routes per receiver. No per-run
    standardization: that would erase parts of the source-amplitude mechanism.
    Physical lag is quantized at the chosen TR (1 or 2 seconds recommended).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}")
    if runs < 1 or frames < 32 or not 0 < tr <= 2 or min(process_noise, observation_noise) < 0:
        raise ValueError("need runs>=1, frames>=32, 0<TR<=2 and nonnegative noise")
    rng = np.random.default_rng(seed)
    n = N_REGIONS
    grid = np.arange(int(np.floor(6 / tr + 1e-9)) + 1) * tr
    L = len(grid)
    route = np.zeros((n, n), dtype=bool)
    dynamics = np.zeros_like(route)
    e = np.zeros((n, n))
    lag_dist = np.zeros((n, n, L))
    for j in range(4, n):
        i, k = j - 4, (j - 3) % 4
        route[[i, k], j] = True
        e[i, j], e[k, j] = .38 + .025 * i, .22 + .02 * i
        for src, seconds in ((i, 2.), (k, 4.)):
            lag_dist[src, j, np.argmin(abs(grid - seconds))] = 1.
        dynamics[j, 4 + (j - 3) % 4] = True
    g = np.r_[np.ones(4), [.8, 1.0, 1.2, .9]]
    innovation = np.r_[[.52, .46, .55, .49], np.full(4, process_noise)]
    off = np.zeros((n, n))
    off[dynamics.T] = .075
    decay = np.r_[[.42, .51, .58, .65], [.45, .50, .55, .48]]

    delay = np.linspace(.2, 2., n)
    amplitude = np.linspace(.10, .22, n)
    hrf_offsets = np.linspace(0., 1.1, n)
    if scenario == "source":
        innovation[SOURCE] *= .50
    elif scenario == "pathway":
        e[SOURCE, TARGET] *= .40
    elif scenario == "receiver":
        g[TARGET] *= .40
    elif scenario == "lag":
        lag_dist[SOURCE, TARGET] = 0.
        lag_dist[SOURCE, TARGET, np.argmin(abs(grid - 6.))] = 1.
    elif scenario == "vascular":
        delay[TARGET] += 2.
        amplitude[TARGET] *= 1.8
        hrf_offsets[TARGET] += 1.5
    elif scenario == "recurrent":
        # Increase one recurrent edge; preserve strict row diagonal dominance.
        off[5, 4] *= 3.
    elif scenario == "scale_alias":
        # Exactly indistinguishable from baseline, including all observations.
        g[TARGET] *= 2.
        e[:, TARGET] *= .5

    A = off - np.diag(np.abs(off).sum(1) + decay)
    total = e.sum(0)
    q = np.divide(e[:, :, None] * lag_dist, total[None, :, None],
                  out=np.zeros_like(lag_dist), where=total[None, :, None] > 0)
    B = np.diag(g * total)
    C = e[:, :, None] * g[None, :, None] * lag_dist
    Ad = expm(A * tr)
    # Independent exact zero-order-hold integral, on the actual effective input.
    integral = np.linalg.solve(A, Ad - np.eye(n))
    warm = max(48, int(np.ceil(40 / tr)))
    length = frames + warm
    z = rng.standard_normal((runs, n, length))
    x = np.zeros_like(z)
    for t in range(length - 1):
        indices = t - np.arange(L)
        hist = x[:, :, np.maximum(indices, 0)] * (indices >= 0)[None, None, :]
        u = np.einsum("ijl,bil->bj", C, hist)
        x[:, :, t + 1] = x[:, :, t] @ Ad.T + u @ integral.T + z[:, :, t] * innovation * np.sqrt(tr)
    x = x[:, :, warm:].copy()
    # Observations start with zero prehistory, as in the model's measurement
    # operator. Evaluation excludes the HRF and lag startup interval.
    hr = _impulse_hrf(tr, hrf_offsets)
    neural = _convolve(x, hr)
    t = np.arange(frames) * tr
    phases = rng.uniform(0, 2 * np.pi, (runs, 2))
    s = np.sin(2 * np.pi * .035 * t + phases[:, 0, None])
    s += .55 * np.sin(2 * np.pi * .075 * t + phases[:, 1, None])
    vascular = _vascular(s, delay, amplitude, tr)
    y = neural + vascular + observation_noise * rng.standard_normal(x.shape)
    return World(scenario, tr, grid, route, dynamics, A, B, e, g, q, C,
                 x, y, hr, s, delay, amplitude, neural, vascular, innovation)


def known_A_oracle(w: World, n_train: int) -> np.ndarray:
    """Privileged diagnostic: fit signed lag coefficients with true A and x.

    It is not a competitor with equal information to NMD. If even this fit
    cannot recover the coefficients, the design/noise/excitation is inadequate.
    NMD does not see these coefficients or true A during fitting.
    """
    x = w.x[:n_train]
    L = len(w.lag_seconds)
    t = np.arange(L-1, x.shape[-1]-1)
    ad = expm(w.A_c * w.tr)
    integ = np.linalg.solve(w.A_c, ad - np.eye(len(ad)))
    resid = x[:, :, t+1] - np.einsum("ij,bjt->bit", ad, x[:, :, t])
    raw_input = np.linalg.solve(integ, resid)
    result = np.zeros_like(w.effective)
    for j in range(N_REGIONS):
        src = np.flatnonzero(w.route_mask[:, j])
        if not len(src):
            continue
        X = np.stack([x[:, i, t-l].reshape(-1) for i in src for l in range(L)], axis=1)
        beta, *_ = np.linalg.lstsq(X, raw_input[:, j].reshape(-1), rcond=None)
        result[src, j] = beta.reshape(len(src), L)
    return result
