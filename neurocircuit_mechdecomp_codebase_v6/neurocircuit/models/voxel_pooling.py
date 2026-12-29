"""Learned voxel-to-parcel pooling: each voxel's weight in its parcel is learned.

A parcel's value at frame t is sum_v w_v(t) y_v(t) over its voxels, with w(t) the
softmax over that parcel's voxels of

    log(reference weight_v) + static(features_v)  [+ dynamic(e_v(t))]

`static` is a small MLP shared by every region plus a per-region linear term, both on
standardized voxel features (tissue fractions, signal quality, position; see
`pooling_inputs`). The optional `dynamic` term reweights voxels frame by frame from how
far each one sits from its parcel's consensus at that frame. All learned terms start at
zero, so the initial pooling reproduces the run's own parcel series exactly.

By default the signal features summarize the whole run, including the frames being
predicted. With `pooling_inputs(..., stats_every=k)` they come from earlier frames only:
frames are taken in blocks of k, and each block gets the statistics of every frame
before it, so the pooled value at frame t depends on frames up to t only.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

COMPUTED_FEATURES = ("log_tsnr", "log_relative_sd", "lag1_autocorrelation",
                     "parcel_correlation", "centroid_distance")


def segment_sum(x: torch.Tensor, segment: torch.Tensor, n: int) -> torch.Tensor:
    """Sum rows of x [V,...] into n segments."""
    return torch.zeros((n,) + x.shape[1:], dtype=x.dtype, device=x.device).index_add(0, segment, x)


def segment_softmax(logits: torch.Tensor, segment: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of logits [V] or [V,T] over the rows of each segment (per column)."""
    with torch.no_grad():  # the shift only guards exp(); softmax does not depend on it
        index = segment if logits.ndim == 1 else segment[:, None].expand_as(logits)
        top = torch.full((n,) + logits.shape[1:], -torch.inf, dtype=logits.dtype,
                         device=logits.device).scatter_reduce(0, index, logits, "amax")
    e = torch.exp(logits - top[segment])
    return e / segment_sum(e, segment, n)[segment]


class LearnedParcelPooling(nn.Module):
    def __init__(self, n_regions: int, n_features: int, *, dynamic: bool = False, hidden: int = 16):
        super().__init__()
        if n_regions < 1 or n_features < 1 or hidden < 1:
            raise ValueError("Invalid pooling size")
        self.n_regions = int(n_regions)
        self.mlp = nn.Sequential(nn.Linear(n_features, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.region_gain = nn.Parameter(torch.zeros(n_regions, n_features))
        self.dynamic = bool(dynamic)
        if self.dynamic:
            # Logit change per unit |e| and e^2, e = voxel z-score minus its parcel's.
            self.dynamic_gain = nn.Parameter(torch.zeros(2))

    def static_logits(self, features, parcel, log_weight):
        """[V] from features [V,F], or [V,B] from one feature set per block, [V,B,F]."""
        gain = self.region_gain[parcel]
        if features.ndim == 3:
            gain, log_weight = gain[:, None], log_weight[:, None]
        return log_weight + self.mlp(features).squeeze(-1) + (gain * features).sum(-1)

    def weights(self, voxels, scale, parcel, log_weight, features, offset=None, block=None):
        """Voxel weights summing to 1 per parcel: [V], or [V,T] when dynamic or when the
        features come per block of frames (`block` [T]: each frame's block)."""
        logits = self.static_logits(features, parcel, log_weight)
        w = segment_softmax(logits, parcel, self.n_regions)
        if block is not None:
            logits, w = logits[:, block], w[:, block]
        if not self.dynamic:
            return w
        if block is None:
            z = voxels / scale[:, None]
        else:  # past mean and SD of each block; scale is inf where a block has no past
            z = (voxels - offset[:, block]) / scale[:, block]
        if w.ndim == 1:
            w, logits = w[:, None], logits[:, None]
        deviation = z - segment_sum(w * z, parcel, self.n_regions)[parcel]
        logits = (logits + self.dynamic_gain[0] * deviation.abs()
                  + self.dynamic_gain[1] * deviation.square())
        return segment_softmax(logits, parcel, self.n_regions)

    def forward(self, voxels, scale, parcel, log_weight, features, offset=None, block=None):
        """Pooled parcel series [R,T] from centred voxel series [V,T]."""
        w = self.weights(voxels, scale, parcel, log_weight, features, offset, block)
        return segment_sum((w[:, None] if w.ndim == 1 else w) * voxels, parcel, self.n_regions)


def _standardize(f):
    sd = f.std()
    return np.zeros_like(f) if sd <= 1e-12 else np.clip((f - f.mean()) / sd, -5, 5)


def _centroid_distance(pv):
    """Each voxel's distance from its parcel's centroid, in units of the parcel's RMS radius."""
    R, parcel = len(pv.roi_ids), pv.parcel
    xyz = pv.ijk @ pv.affine[:3, :3].T + pv.affine[:3, 3]
    centre, radius = np.zeros((R, 3)), np.zeros(R)
    for r in range(R):
        m = parcel == r
        centre[r] = xyz[m].mean(0)
        radius[r] = np.sqrt(((xyz[m] - centre[r]) ** 2).sum(1).mean()) + 1e-6
    return np.sqrt(((xyz - centre[parcel]) ** 2).sum(1)) / radius[parcel]


def _reference(pv, yc):
    """Each parcel's series [R,T] under the run's own voxel weights."""
    ref = np.zeros((len(pv.roi_ids), yc.shape[1]))
    for r in range(len(ref)):
        m = pv.parcel == r
        w = pv.weight[m].astype(np.float64)
        ref[r] = w @ yc[m] / w.sum()
    return ref


def pooling_inputs(pv, window, device="cpu", stats_every=0):
    """(tensors for LearnedParcelPooling, feature names) from one run's ParcelVoxels.

    Features, each standardized over the run's voxels: every stored tissue fraction
    (e.g. gm, wm, csf), log temporal SNR, log SD relative to the parcel's median voxel,
    lag-1 autocorrelation, correlation with the parcel's reference series, and distance
    from the parcel centroid in units of the parcel's RMS radius.

    By default the signal statistics summarize the whole retained segment, including the
    frames being predicted, like the run's per-region rescaling (offline analysis). With
    stats_every=k, frames go in blocks of k and each block gets the statistics of the
    frames before it only (features [V,B,F]; `block` maps frames to blocks). The first
    block has no earlier frames, so its signal features are 0, the voxel average, and the
    per-frame term of dynamic pooling is off there. Voxels are then centred on the
    segment's first frame instead of their mean, which would include later frames.
    """
    y = pv.voxels[:, window].astype(np.float64)
    if stats_every:
        return _past_pooling_inputs(pv, y, int(stats_every), device)
    mean = y.mean(1)
    yc = y - mean[:, None]
    sd = yc.std(1)
    if (sd <= 1e-8).any():
        raise ValueError("Constant voxel in the retained segment")
    R, parcel = len(pv.roi_ids), pv.parcel
    ref = _reference(pv, yc)
    median_sd = np.array([np.median(sd[parcel == r]) for r in range(R)])
    z = yc / sd[:, None]
    zref = (ref - ref.mean(1, keepdims=True)) / (ref.std(1, keepdims=True) + 1e-12)
    computed = {
        "log_tsnr": np.log(np.abs(mean) / sd + 1e-6),
        "log_relative_sd": np.log(sd / median_sd[parcel]),
        "lag1_autocorrelation": (z[:, 1:] * z[:, :-1]).mean(1),
        "parcel_correlation": (z * zref[parcel]).mean(1),
        "centroid_distance": _centroid_distance(pv),
    }
    names = sorted(pv.features) + list(COMPUTED_FEATURES)
    feats = np.stack([_standardize(np.asarray(pv.features[k] if k in pv.features else computed[k],
                                              np.float64)) for k in names], 1)
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
    return {"voxels": t(yc), "scale": t(sd), "parcel": t(parcel, torch.long),
            "log_weight": t(np.log(np.maximum(pv.weight, 1e-12))), "features": t(feats)}, names


def _past_pooling_inputs(pv, y, k, device):
    """pooling_inputs with stats_every=k: block b (frames b*k to b*k+k-1) gets statistics
    of frames 0 to b*k-1, from running sums; each matches the whole-segment statistic of
    that prefix."""
    V, T = y.shape
    if k < 3 or k >= T:
        raise ValueError("stats_every must be at least 3 frames and shorter than the segment")
    R, parcel = len(pv.roi_ids), pv.parcel
    n = np.arange(k, T, k)  # frames before blocks 1..B-1
    yc = y - y[:, :1]
    upto = lambda a: np.cumsum(a, 1)[:, n - 1]  # sums over frames 0..n-1
    s1 = upto(yc)
    mean = s1 / n
    var = upto(yc ** 2) / n - mean ** 2
    if (var <= 1e-16).any():
        raise ValueError("Constant voxel in the frames before a block")
    sd = np.sqrt(var)
    # sum over t = 1..n-1 of yc_t yc_(t-1); yc_0 = 0, so sum over t = 1..n-1 of yc_t is s1
    lag = np.cumsum(yc[:, 1:] * yc[:, :-1], 1)[:, n - 2]
    lag1 = (lag - mean * (2 * s1 - yc[:, n - 1]) + (n - 1) * mean ** 2) / ((n - 1) * var)
    ref = _reference(pv, yc)
    rmean = upto(ref) / n
    rsd = np.sqrt(np.maximum(upto(ref ** 2) / n - rmean ** 2, 0))
    corr = (upto(yc * ref[parcel]) / n - mean * rmean[parcel]) / (sd * (rsd[parcel] + 1e-12))
    median_sd = np.stack([np.median(sd[parcel == r], 0) for r in range(R)])
    computed = {"log_tsnr": np.log(np.abs(y[:, :1] + mean) / sd + 1e-6),
                "log_relative_sd": np.log(sd / median_sd[parcel]),
                "lag1_autocorrelation": lag1, "parcel_correlation": corr}
    static = {"centroid_distance": _centroid_distance(pv), **pv.features}
    names = sorted(pv.features) + list(COMPUTED_FEATURES)
    feats = np.zeros((V, len(n) + 1, len(names)))
    for j, name in enumerate(names):
        if name in static:
            feats[:, :, j] = _standardize(np.asarray(static[name], np.float64))[:, None]
        else:
            feats[:, 1:, j] = np.stack([_standardize(c) for c in computed[name].T], 1)
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
    return {"voxels": t(yc), "scale": t(np.c_[np.full(V, np.inf), sd]), "offset": t(np.c_[np.zeros(V), mean]),
            "parcel": t(parcel, torch.long), "log_weight": t(np.log(np.maximum(pv.weight, 1e-12))),
            "features": t(feats), "block": t(np.arange(T) // k, torch.long)}, names
