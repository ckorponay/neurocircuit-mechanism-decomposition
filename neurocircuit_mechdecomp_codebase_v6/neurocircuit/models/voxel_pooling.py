"""Learned voxel-to-parcel pooling: each voxel's weight in its parcel is learned.

A parcel's value at frame t is sum_v w_v(t) y_v(t) over its voxels, with w(t) the
softmax over that parcel's voxels of

    log(reference weight_v) + static(features_v)  [+ dynamic(e_v(t))]

`static` is a small MLP shared by every region plus a per-region linear term, both on
standardized voxel features (tissue fractions, signal quality, position; see
`pooling_inputs`). The optional `dynamic` term reweights voxels frame by frame from how
far each one sits from its parcel's consensus at that frame. All learned terms start at
zero, so the initial pooling reproduces the run's own parcel series exactly.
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
        return (log_weight + self.mlp(features).squeeze(-1)
                + (self.region_gain[parcel] * features).sum(-1))

    def weights(self, voxels, scale, parcel, log_weight, features):
        """Voxel weights summing to 1 per parcel: [V], or [V,T] when dynamic."""
        logits = self.static_logits(features, parcel, log_weight)
        w = segment_softmax(logits, parcel, self.n_regions)
        if not self.dynamic:
            return w
        z = voxels / scale[:, None]
        deviation = z - segment_sum(w[:, None] * z, parcel, self.n_regions)[parcel]
        logits = (logits[:, None] + self.dynamic_gain[0] * deviation.abs()
                  + self.dynamic_gain[1] * deviation.square())
        return segment_softmax(logits, parcel, self.n_regions)

    def forward(self, voxels, scale, parcel, log_weight, features):
        """Pooled parcel series [R,T] from demeaned voxel series [V,T]."""
        w = self.weights(voxels, scale, parcel, log_weight, features)
        return segment_sum((w[:, None] if w.ndim == 1 else w) * voxels, parcel, self.n_regions)


def _standardize(f):
    sd = f.std()
    return np.zeros_like(f) if sd <= 1e-12 else np.clip((f - f.mean()) / sd, -5, 5)


def pooling_inputs(pv, window, device="cpu"):
    """(tensors for LearnedParcelPooling, feature names) from one run's ParcelVoxels.

    Features, each standardized over the run's voxels: every stored tissue fraction
    (e.g. gm, wm, csf), log temporal SNR, log SD relative to the parcel's median voxel,
    lag-1 autocorrelation, correlation with the parcel's reference series, and distance
    from the parcel centroid in units of the parcel's RMS radius. Like the run's per-
    region rescaling, they summarize the whole retained segment (offline analysis).
    """
    y = pv.voxels[:, window].astype(np.float64)
    mean = y.mean(1)
    yc = y - mean[:, None]
    sd = yc.std(1)
    if (sd <= 1e-8).any():
        raise ValueError("Constant voxel in the retained segment")
    R, parcel = len(pv.roi_ids), pv.parcel
    ref = np.zeros((R, y.shape[1]))
    median_sd, radius = np.zeros(R), np.zeros(R)
    xyz = pv.ijk @ pv.affine[:3, :3].T + pv.affine[:3, 3]
    centre = np.zeros((R, 3))
    for r in range(R):
        m = parcel == r
        w = pv.weight[m].astype(np.float64)
        ref[r] = w @ yc[m] / w.sum()
        median_sd[r] = np.median(sd[m])
        centre[r] = xyz[m].mean(0)
        radius[r] = np.sqrt(((xyz[m] - centre[r]) ** 2).sum(1).mean()) + 1e-6
    z = yc / sd[:, None]
    zref = (ref - ref.mean(1, keepdims=True)) / (ref.std(1, keepdims=True) + 1e-12)
    computed = {
        "log_tsnr": np.log(np.abs(mean) / sd + 1e-6),
        "log_relative_sd": np.log(sd / median_sd[parcel]),
        "lag1_autocorrelation": (z[:, 1:] * z[:, :-1]).mean(1),
        "parcel_correlation": (z * zref[parcel]).mean(1),
        "centroid_distance": np.sqrt(((xyz - centre[parcel]) ** 2).sum(1)) / radius[parcel],
    }
    names = sorted(pv.features) + list(COMPUTED_FEATURES)
    feats = np.stack([_standardize(np.asarray(pv.features[k] if k in pv.features else computed[k],
                                              np.float64)) for k in names], 1)
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
    return {"voxels": t(yc), "scale": t(sd), "parcel": t(parcel, torch.long),
            "log_weight": t(np.log(np.maximum(pv.weight, 1e-12))), "features": t(feats)}, names
