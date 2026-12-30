"""Portable run container, BIDS derivative extraction, and leakage-safe splits."""
from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import re
import csv
import numpy as np
from neurocircuit.data.schema import TimeseriesRecord
from neurocircuit.preprocessing.rapidtide_adapter import load_roi_label_map


def save_run(path, rec):
    rec.validate()
    if not np.isfinite(rec.timeseries).all() or not np.isfinite(rec.tr_seconds):
        raise ValueError("Nonfinite run")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = asdict(rec)
    for k in ("timeseries", "roi_ids", "valid_mask"):
        header.pop(k)
    np.savez_compressed(p, bold=rec.timeseries, roi_ids=np.asarray(rec.roi_ids),
        valid_mask=np.ones(rec.timeseries.shape[1], bool) if rec.valid_mask is None else rec.valid_mask,
        metadata_json=np.asarray(json.dumps(header)))
    return p


def load_run(path):
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z["metadata_json"].item()))
        rec = TimeseriesRecord(**info, timeseries=np.asarray(z["bold"], dtype=np.float32),
            roi_ids=z["roi_ids"].astype(str).tolist(), valid_mask=z["valid_mask"].astype(bool))
    rec.validate()
    if not np.isfinite(rec.timeseries).all() or not np.isfinite(rec.tr_seconds):
        raise ValueError(f"Nonfinite data: {path}")
    return rec


def contiguous_window(rec, max_frames, min_frames, *, drop_initial=0):
    """Keep the longest *contiguous* valid segment; never concatenate censored frames.

    `drop_initial` discards that many frames from the START of the run before the
    segment is chosen. Use it for non-steady-state (T1 equilibration) volumes: some
    acquisitions retain a first volume whose intensity is tens of standard deviations
    above the rest of the run, which corrupts any later per-run rescaling. Because
    only leading frames are removed, the retained segment is still regularly sampled;
    this is NOT scrubbing, and no interior frame is ever dropped.
    """
    if drop_initial < 0:
        raise ValueError("drop_initial must be >= 0")
    m = np.ones(rec.timeseries.shape[1], bool) if rec.valid_mask is None else rec.valid_mask
    if drop_initial:
        # Copy so a caller's valid_mask is never mutated.
        m = np.asarray(m).copy()
        m[:drop_initial] = False
    cuts = np.flatnonzero(np.diff(np.r_[False, m, False]))
    spans = list(zip(cuts[::2], cuts[1::2]))
    if not spans:
        raise ValueError("No valid timepoints")
    start, end = max(spans, key=lambda p:p[1]-p[0])
    end = min(end, start + max_frames) if max_frames else end
    if end-start < min_frames:
        raise ValueError("Insufficient contiguous valid frames")
    return slice(int(start), int(end))


def subject_split(records, seed=0):
    """Group all sessions/runs by dataset and subject. Separate datasets can reuse IDs."""
    groups = sorted({(r.dataset, r.subject_id) for r in records})
    if len(groups) < 3:
        raise ValueError("Need >=3 distinct dataset/subject groups for train/validation/test")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_hold = max(1, int(n * .15))
    assign = {g: ("test" if i < n_hold else "validation" if i < 2*n_hold else "train")
              for i,g in enumerate(groups)}
    return [assign[(r.dataset,r.subject_id)] for r in records]


def entity(path, key):
    m = re.search(r"(?:^|_)" + key + r"-([^_\.]+)", Path(path).name)
    return m.group(1) if m else None


def average_onto_grid(img, affine, ijk):
    """Mean of a 3D map over the footprint of each voxel ijk [N,3] of the grid `affine`.

    The map is read as piecewise-constant voxels at a regular supersampled grid inside
    each target voxel (at least two samples per map voxel along every axis), so a 1 mm
    tissue map gives each 3 mm BOLD voxel its partial-volume fraction instead of the
    value at its centre. On an identical grid it returns the map values unchanged.
    Samples outside the map count as 0.
    """
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError("Voxel map must be a 3D image")
    to_map = np.linalg.inv(img.affine) @ affine
    # Target voxel edges measured in map voxels set the samples needed per axis.
    counts = [max(1, int(np.ceil(2 * np.linalg.norm(to_map[:3, ax]) - 1e-6))) for ax in range(3)]
    offsets = [(np.arange(n) + .5) / n - .5 for n in counts]
    grid = np.stack(np.meshgrid(*offsets, indexing="ij"), -1).reshape(-1, 3)
    ijk = np.asarray(ijk, dtype=np.float64)
    total = np.zeros(len(ijk))
    for o in grid:
        # Nearest map voxel: voxel k spans [k - 0.5, k + 0.5) in map coordinates.
        idx = np.floor((ijk + o) @ to_map[:3, :3].T + to_map[:3, 3] + .5).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < data.shape), axis=1)
        total[inside] += data[tuple(idx[inside].T)]
    return total / len(grid)


def template_entity(path):
    """Template named by a BIDS space- or TemplateFlow tpl- filename entity, if any."""
    return entity(path, "space") or entity(path, "tpl")


def _same_template(path, atlas_space, what):
    if template_entity(path) != atlas_space:
        raise ValueError(f"{what} must name the BOLD template in a space- or tpl- entity; "
                         "a native/T1w-space map would be misaligned")


def extract_bids_run(bold, atlas, roi_map, *, dataset, atlas_space,
                     sidecar=None, brain_mask=None, min_coverage=.8, tr=None,
                     voxel_weights=None, weighted_rois=None, return_voxels=False,
                     voxel_features=None):
    """Read an already preprocessed volume, not raw BIDS. No cross-template warp.

    Each parcel is the mean of its covered voxels. With `voxel_weights`, a 3D map in
    the same template (e.g. the subject's fMRIPrep label-GM_probseg), parcels listed in
    `weighted_rois` (default: all) become weighted means: each voxel counts in
    proportion to the map's partial-volume average over that voxel, so a voxel with
    twice the gray-matter fraction of another counts twice as much.

    With `return_voxels`, returns (record, ParcelVoxels) for learned pooling: every
    covered voxel's series, its parcel and weight, and `voxel_features` ({name: 3D map
    in the same template}) averaged over each voxel like the weights.
    """
    import nibabel as nib
    from nibabel.processing import resample_from_to
    bold = Path(bold)
    if not entity(bold, "sub") or entity(bold, "space") != atlas_space:
        raise ValueError("BOLD BIDS subject/space mismatch. Use an atlas in exactly the derivative template.")
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0,1]")
    atlas = Path(atlas)
    if entity(atlas, "space") and entity(atlas, "space") != atlas_space:
        raise ValueError("Atlas filename space mismatch")
    # Built NMD atlas encodes template in filename, not BIDS space entity.
    if "MNI152NLin" in atlas.name and atlas_space not in atlas.name:
        raise ValueError("Atlas filename template mismatch")
    img = nib.load(str(bold))
    if len(img.shape) != 4:
        raise ValueError("Expected volumetric 4D preprocessed BOLD")
    original = nib.load(str(atlas))
    if len(original.shape) != 3:
        raise ValueError("Atlas must be a 3D label image")
    ids, labels = load_roi_label_map(roi_map)
    a = np.asarray(resample_from_to(original, (img.shape[:3], img.affine), order=0).dataobj)
    b = img.get_fdata(dtype=np.float32)
    covered = np.isfinite(b).all(axis=-1) & (np.std(b,axis=-1) > 1e-8)
    if brain_mask:
        mask = nib.load(str(brain_mask))
        if mask.shape != img.shape[:3] or not np.allclose(mask.affine,img.affine):
            raise ValueError("Brain mask grid mismatch")
        covered &= np.asarray(mask.dataobj) > 0
    weighted = set(ids if weighted_rois is None else weighted_rois)
    weights = None
    for path in (voxel_features or {}).values():
        _same_template(path, atlas_space, "Voxel feature map")
    if voxel_weights is not None:
        _same_template(voxel_weights, atlas_space, "Voxel weight map")
        if weighted - set(ids):
            raise ValueError(f"Unknown weighted ROIs: {sorted(weighted - set(ids))[:5]}")
        needed = np.argwhere(covered & np.isin(a, [l for n, l in zip(ids, labels) if n in weighted]))
        weights = np.zeros(img.shape[:3], np.float64)
        weights[tuple(needed.T)] = average_onto_grid(nib.load(str(voxel_weights)), img.affine, needed)
        if not np.isfinite(weights).all() or weights.min() < 0:
            raise ValueError("Voxel weights must be finite and nonnegative")
    means, fractions, weight_mean, effective, voxel_sets = [], [], [], [], []
    native = np.asarray(original.dataobj)
    native_volume = abs(np.linalg.det(original.affine[:3,:3]))
    target_volume = abs(np.linalg.det(img.affine[:3,:3]))
    for name,l in zip(ids, labels):
        region = a == l
        good = region & covered
        # Account for truncation outside the functional grid as well as in-grid coverage.
        expected = np.count_nonzero(native == l)*native_volume
        fraction = min(good.sum() / max(1,region.sum()),
                       good.sum()*target_volume / max(1e-12,expected), 1.)
        fractions.append(float(fraction))
        if fraction < min_coverage or not good.any():
            raise ValueError(f"{name}: insufficient BOLD coverage ({fraction:.1%})")
        uniform = weights is None or name not in weighted
        if return_voxels:
            voxel_sets.append((np.argwhere(good), None if uniform else weights[good]))
        if uniform:
            means.append(b[good].mean(axis=0))
            weight_mean.append(None)
            effective.append(None)
            continue
        w = weights[good]
        if w.sum() <= 1e-6 * w.size:
            raise ValueError(f"{name}: its covered voxels carry no weight in {voxel_weights}")
        means.append(w @ b[good] / w.sum())
        weight_mean.append(float(w.mean()))
        # Kish effective sample size as a fraction of the voxel count.
        effective.append(float(w.sum()**2 / (w.size * (w**2).sum())))
    sidecar = Path(sidecar) if sidecar else bold.with_name(bold.name.removesuffix(".nii.gz").removesuffix(".nii")+".json")
    meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    header_tr = float(img.header.get_zooms()[3])
    unit = img.header.get_xyzt_units()[1]
    header_tr *= {"sec":1,"msec":.001,"usec":1e-6}.get(unit,1)
    resolved = float(tr if tr is not None else meta.get("RepetitionTime",header_tr))
    if "RepetitionTime" in meta and not np.isclose(resolved,float(meta["RepetitionTime"]),atol=1e-5):
        raise ValueError("TR override/sidecar disagreement")
    if unit in ("sec","msec","usec") and not np.isclose(resolved,header_tr,atol=1e-4):
        raise ValueError("NIfTI and BIDS TR disagree")
    stem = "_".join(part for part in bold.name.removesuffix(".nii.gz").split("_")
                    if not part.startswith(("space-","res-","desc-")) and part!="bold")
    meta = {"source":"bids_derivative","path":str(bold),"space":atlas_space,
            "atlas":str(atlas),"coverage":fractions,"processing":"unregressed_derivative",
            "parcel_weighting":"uniform"}
    if weights is not None:
        meta.update(parcel_weighting="voxel_map", voxel_weights=str(voxel_weights),
                    weight_mean=weight_mean, weight_effective_fraction=effective)
    rec = TimeseriesRecord(entity(bold,"sub"),entity(bold,"ses") or "none",stem,
        dataset,resolved,np.asarray(means,np.float32),ids,metadata=meta)
    if not return_voxels:
        return rec
    from neurocircuit.data.voxels import ParcelVoxels
    ijk = np.concatenate([v for v, _ in voxel_sets])
    pv = ParcelVoxels(b[tuple(ijk.T)],
        np.concatenate([np.full(len(v), k) for k, (v, _) in enumerate(voxel_sets)]),
        np.concatenate([np.ones(len(v)) if w is None else w for v, w in voxel_sets]).astype(np.float32),
        ids, ijk, img.affine.astype(np.float64),
        {k: average_onto_grid(nib.load(str(p)), img.affine, ijk).astype(np.float32)
         for k, p in (voxel_features or {}).items()},
        {"subject_id": rec.subject_id, "run_id": rec.run_id, "dataset": dataset, "path": str(bold),
         "feature_maps": {k: str(p) for k, p in (voxel_features or {}).items()},
         "parcel_weighting": meta["parcel_weighting"], "motion_regression": False})
    pv.validate()
    return rec, pv


def motion_qc(rec, confounds, *, regress=False, max_fd_fraction=None):
    """Optional rigid-body motion regression without deleting or interpolating frames.

    The confound table must have been matched to the exact BIDS run. No global,
    WM or CSF regression is performed here to avoid silently removing physiology.
    """
    from dataclasses import replace
    if len(confounds)!=rec.timeseries.shape[1] or "framewise_displacement" not in confounds:
        raise ValueError("Confound table length/FD mismatch")
    fd=np.asarray(confounds["framewise_displacement"],float)
    # First FD can be undefined by construction; no other missing frames accepted.
    fd=fd.copy()
    if np.isnan(fd[0]): fd[0]=0
    if not np.isfinite(fd).all():
        raise ValueError("Nonfinite FD after first frame")
    frac=float(np.mean(fd>.5))
    if max_fd_fraction is not None and frac>max_fd_fraction:
        raise ValueError(f"Motion QC: {frac:.1%} frames exceed 0.5 mm")
    info={**rec.metadata,"mean_fd":float(np.mean(fd)),"fraction_fd_gt_0.5":frac,
          "motion_regression":bool(regress)}
    if not regress:
        return replace(rec,metadata=info)
    return replace(rec,timeseries=regress_motion(rec.timeseries,confounds),metadata=info)


def regress_motion(x, confounds):
    """Remove the 24 motion regressors from x [N,T] (ROIs or voxels), keeping each row's
    mean, scale and timing. Linear, so pooling voxels before or after gives the same parcels."""
    columns=("trans_x","trans_y","trans_z","rot_x","rot_y","rot_z")
    motion=np.asarray(confounds[list(columns)],float)
    if len(motion)!=x.shape[1]:
        raise ValueError("Confound table length mismatch")
    if not np.isfinite(motion).all():
        raise ValueError("Nonfinite motion regressors")
    derivative=np.diff(motion,axis=0,prepend=motion[0:1])
    design=np.column_stack((motion,derivative,motion**2,derivative**2))
    design-=design.mean(0)
    # Remove motion effects while preserving original ROI mean/scale and timing.
    beta=np.linalg.lstsq(design,x.T,rcond=None)[0]
    return (x.T-design@beta).T.astype(np.float32)
