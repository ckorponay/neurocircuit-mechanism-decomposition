"""Voxel time series behind a run's parcels, for learned voxel-to-parcel pooling.

A run's companion file `<runs>/<run stem>/voxels.npz` (next to the per-run `rshrf/`
folder of the hemodynamic workflow) holds every covered voxel of every parcel. The
run's own parcel series must equal sum(weight * voxels) / sum(weight) within each
parcel; `load_voxels` checks that, so a companion cannot drift from its run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ParcelVoxels:
    voxels: np.ndarray            # [V,T] float32, BOLD units, same processing as the run
    parcel: np.ndarray            # [V] int, index into roi_ids
    weight: np.ndarray            # [V] float32 >= 0, the weights behind the run's parcels
    roi_ids: Sequence[str]
    ijk: np.ndarray               # [V,3] voxel indices on the BOLD grid
    affine: np.ndarray            # [4,4] BOLD grid affine
    features: dict[str, np.ndarray] = field(default_factory=dict)  # name -> [V] float32
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        v = np.asarray(self.voxels)
        n = v.shape[0] if v.ndim == 2 else -1
        if v.ndim != 2 or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("voxels must be finite float32 [V,T]")
        if self.parcel.shape != (n,) or self.weight.shape != (n,) or self.ijk.shape != (n, 3):
            raise ValueError("parcel, weight and ijk must have one row per voxel")
        if self.affine.shape != (4, 4):
            raise ValueError("affine must be 4x4")
        if not np.isfinite(self.weight).all() or self.weight.min() < 0:
            raise ValueError("weights must be finite and nonnegative")
        if n == 0 or self.parcel.min() < 0 or self.parcel.max() >= len(self.roi_ids):
            raise ValueError("parcel indices must address roi_ids")
        if not (np.bincount(self.parcel, weights=self.weight, minlength=len(self.roi_ids)) > 0).all():
            raise ValueError("every parcel needs voxels with positive weight")
        for name, f in self.features.items():
            if f.shape != (n,) or not np.isfinite(f).all():
                raise ValueError(f"feature {name} must be finite [V]")

    def parcel_series(self, weight=None):
        """Weighted parcel means [R,T]: by default the ones the run stores."""
        weight = self.weight if weight is None else np.asarray(weight)
        if weight.shape != self.parcel.shape or not np.isfinite(weight).all() or weight.min() < 0:
            raise ValueError("weight must be finite and nonnegative, one per voxel")
        out = np.zeros((len(self.roi_ids), self.voxels.shape[1]))
        for r in range(len(out)):
            m = self.parcel == r
            w = weight[m].astype(np.float64)
            if w.sum() <= 0:
                raise ValueError(f"No positive weight in parcel {self.roi_ids[r]}")
            out[r] = w @ self.voxels[m] / w.sum()
        return out


def voxel_path(run_path):
    """Companion file of a run: <runs>/<run stem>/voxels.npz."""
    run_path = Path(run_path)
    return run_path.parent / run_path.stem / "voxels.npz"


def save_voxels(path, pv):
    pv.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(pv.features)
    np.savez_compressed(p, voxels=pv.voxels, parcel=pv.parcel.astype(np.int16),
        weight=pv.weight.astype(np.float32), ijk=pv.ijk.astype(np.int16), affine=pv.affine,
        roi_ids=np.asarray(pv.roi_ids), feature_names=np.asarray(names, dtype=str),
        features=np.stack([pv.features[k] for k in names], 1).astype(np.float32) if names
        else np.zeros((len(pv.parcel), 0), np.float32),
        metadata_json=np.asarray(json.dumps(pv.metadata)))
    return p


def load_voxels(path, record=None):
    """Load a companion file; with `record`, check it belongs to that run (identity,
    regions, length, and that it reproduces the run's parcel series)."""
    with np.load(path, allow_pickle=False) as z:
        names = z["feature_names"].astype(str).tolist()
        pv = ParcelVoxels(np.asarray(z["voxels"], np.float32), z["parcel"].astype(np.int64),
            z["weight"].astype(np.float32), z["roi_ids"].astype(str).tolist(),
            z["ijk"].astype(np.int64), z["affine"].astype(np.float64),
            {k: z["features"][:, i].astype(np.float32) for i, k in enumerate(names)},
            json.loads(str(z["metadata_json"].item())))
    pv.validate()
    if record is not None:
        ident = {k: str(getattr(record, k)) for k in ("subject_id", "run_id", "dataset")}
        if any(str(pv.metadata.get(k)) != v for k, v in ident.items()):
            raise ValueError(f"{path} belongs to another run")
        if list(pv.roi_ids) != list(record.roi_ids) or pv.voxels.shape[1] != record.timeseries.shape[1]:
            raise ValueError(f"{path} regions or length differ from its run")
        ref = record.timeseries.astype(np.float64)
        scale = ref.std(axis=1, keepdims=True) + 1e-12
        if np.max(np.abs(pv.parcel_series() - ref) / scale) > 1e-3:
            raise ValueError(f"{path} does not reproduce its run's parcel series")
    return pv
