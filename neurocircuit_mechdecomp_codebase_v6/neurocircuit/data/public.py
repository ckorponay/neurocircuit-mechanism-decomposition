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


def extract_bids_run(bold, atlas, roi_map, *, dataset, atlas_space,
                     sidecar=None, brain_mask=None, min_coverage=.8, tr=None):
    """Read an already preprocessed volume, not raw BIDS. No cross-template warp."""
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
    means, fractions = [], []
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
        means.append(b[good].mean(axis=0))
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
    return TimeseriesRecord(entity(bold,"sub"),entity(bold,"ses") or "none",stem,
        dataset,resolved,np.asarray(means,np.float32),ids,metadata={
            "source":"bids_derivative","path":str(bold),"space":atlas_space,
            "atlas":str(atlas),"coverage":fractions,"processing":"unregressed_derivative"})


def motion_qc(rec, confounds, *, regress=False, max_fd_fraction=None):
    """Optional rigid-body motion regression without deleting or interpolating frames.

    The confound table must have been matched to the exact BIDS run. No global,
    WM or CSF regression is performed here to avoid silently removing physiology.
    """
    from dataclasses import replace
    columns=("trans_x","trans_y","trans_z","rot_x","rot_y","rot_z")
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
    motion=np.asarray(confounds[list(columns)],float)
    if not np.isfinite(motion).all():
        raise ValueError("Nonfinite motion regressors")
    derivative=np.diff(motion,axis=0,prepend=motion[0:1])
    design=np.column_stack((motion,derivative,motion**2,derivative**2))
    design-=design.mean(0)
    # Remove motion effects while preserving original ROI mean/scale and timing.
    beta=np.linalg.lstsq(design,rec.timeseries.T,rcond=None)[0]
    residual=(rec.timeseries.T-design@beta).T.astype(np.float32)
    return replace(rec,timeseries=residual,metadata=info)
