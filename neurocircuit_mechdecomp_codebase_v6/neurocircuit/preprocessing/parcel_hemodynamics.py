"""Experimental parcel-scale RAPIDTIDE and rsHRF, using their native CLI formats."""
from __future__ import annotations
from pathlib import Path
import json
import os
import shutil
import subprocess

import numpy as np
from scipy.io import loadmat
from neurocircuit.data.hemodynamics import normalize_hrf_kernels
from neurocircuit.data.schema import TimeseriesRecord


def rapidtide_parcels(rec, out, *, nprocs=1, null_reps=1000, passes=3,
                       executable="rapidtide"):
    """Pass [T,R] text to RAPIDTIDE; no fictitious voxel neighborhoods.

    Cleaned output retains original BOLD units. The fitted lag, R2, and fit
    status are QC/phenotypes, not local HRF parameters.
    """
    rec.validate()
    x = rec.timeseries
    if rec.metadata.get("processing") not in ("quasiraw","unregressed_derivative"):
        raise ValueError("Parcel RAPIDTIDE requires unregressed, regular-time upstream BOLD")
    if rec.valid_mask is not None and not rec.valid_mask.all():
        raise ValueError("Do not pass censored series to RAPIDTIDE; use contiguous original data")
    if x.shape[1]*rec.tr_seconds < 120 or x.shape[0] < 3:
        raise ValueError("Require >=120 seconds and >=3 parcels for exploratory delay estimation")
    if not np.isfinite(x).all() or np.any(x.std(axis=1) <= 1e-8):
        raise ValueError("Nonfinite or constant parcel")
    if shutil.which(executable) is None:
        raise FileNotFoundError("Install requirements-hemodynamics.txt or activate full NMD environment")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    inp=out/"parcel_input_TxR.txt"
    np.savetxt(inp,x.T,fmt="%.9g")
    prefix=out/"rt"
    cmd=[executable,str(inp),str(prefix),"--datatstep",str(rec.tr_seconds),
         "--denoising","--filterband","lfo","--searchrange","-7.5","15",
         "--spatialfilt","0","--despecklepasses","0","--passes",str(passes),
         "--nprocs",str(nprocs),"--numnull",str(null_reps),"--outputlevel","normal"]
    (out/"command.json").write_text(json.dumps(cmd,indent=2))
    subprocess.run(cmd, check=True)
    if not Path(str(prefix)+"_DONE.txt").exists():
        raise RuntimeError("RAPIDTIDE did not produce completion marker")
    load=lambda suffix: np.loadtxt(str(prefix)+"_"+suffix+".txt",dtype=np.float32)
    cleaned=load("lfofilterCleaned").T
    if cleaned.shape != x.shape or not np.isfinite(cleaned).all():
        raise ValueError("RAPIDTIDE output shape/finite validation failed")
    qc={k:np.atleast_1d(load(s)) for k,s in (
        ("vascular_delay_seconds","maxtimerefined"),("vascular_amplitude","lfofilterCoeff"),
        ("rapidtide_r2","lfofilterR2"),("fit_mask","corrfit"))}
    if any(v.shape != (x.shape[0],) or not np.isfinite(v).all() for v in qc.values()):
        raise ValueError("Invalid RAPIDTIDE parcel QC")
    np.savez_compressed(out/"vascular_qc.npz",roi_ids=np.asarray(rec.roi_ids),
                        tr_seconds=rec.tr_seconds,**qc)
    info={**rec.metadata,"processing":"parcel_rapidtide_cleaned","rapidtide_dir":str(out),
          "rapidtide_fit_fraction":float(np.mean(qc["fit_mask"]>0))}
    return TimeseriesRecord(rec.subject_id,rec.visit_id,rec.run_id,rec.dataset,
        rec.tr_seconds,cleaned,rec.roi_ids,rec.valid_mask,rec.site,rec.scanner,info)


def load_rshrf_mat(path, tr, roi_count):
    """Convert rsHRF 1.7 canon2dd microtime kernels to causal acquisition-grid kernels.

    Sample at 0, TR, 2TR, ... (no arbitrary phase shift). Retain original L1
    magnitude only as a QC proxy; it is not a calibrated neurovascular gain.
    """
    z=loadmat(path,simplify_cells=True)
    para=z["para"]
    h=np.asarray(z["hrfa"],np.float64)
    if h.ndim==1 and roi_count==1:
        h=h[:,None]
    if h.ndim!=2 or h.shape[1]!=roi_count or not np.isfinite(h).all():
        raise ValueError("rsHRF HRF dimensions/finiteness invalid")
    dt=float(para["dt"])
    if not np.isclose(float(para["TR"]),tr,atol=1e-6) or dt<=0 or not np.isfinite(dt):
        raise ValueError("rsHRF TR/microtime mismatch")
    ratio=tr/dt
    stride=int(round(ratio))
    if stride<1 or not np.isclose(ratio,stride,atol=1e-5):
        raise ValueError("rsHRF microtime grid does not divide TR")
    sampled=h[::stride].T
    normalized,gain=normalize_hrf_kernels(sampled)
    events=np.asarray(z["event_number"]).reshape(-1)
    if events.shape != (roi_count,) or np.any(events<1) or np.any(gain<=1e-8):
        raise ValueError("At least one HRF has no detected events or negligible kernel")
    return normalized,gain,events


def estimate_rshrf(rec,out,*,executable="rsHRF",n_jobs=1):
    if rec.metadata.get("processing") not in ("parcel_rapidtide_cleaned","voxel_rapidtide_cleaned"):
        raise ValueError("HRF estimation expects previously vascular-cleaned BOLD")
    if shutil.which(executable) is None:
        raise FileNotFoundError("Install rsHRF via requirements-hemodynamics.txt")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    inp=out/"rshrf_input.txt"
    np.savetxt(inp,rec.timeseries.T,delimiter=",",fmt="%.9g")
    cmd=[executable,str(inp),str(out),"--no-bids","--TR",str(rec.tr_seconds),
         "--estimation","canon2dd","--n_jobs",str(n_jobs)]
    env={**os.environ,"MPLBACKEND":"Agg","QT_QPA_PLATFORM":"offscreen"}
    subprocess.run(cmd,env=env,check=True)
    mat=out/"rshrf_input_hrf_deconv.mat"
    kernel,gain,events=load_rshrf_mat(mat,rec.tr_seconds,len(rec.roi_ids))
    # Keep this linked to the exact run and already-cleaned observation units.
    np.savez_compressed(out/"hrf.npz",hrf_kernel=kernel,estimated_gain_proxy=gain,
        event_number=events,roi_ids=np.asarray(rec.roi_ids),tr_seconds=rec.tr_seconds,
        run_id=rec.run_id,subject_id=rec.subject_id,dataset=rec.dataset,
        visit_id=rec.visit_id,observation="vascular_cleaned")
    return out/"hrf.npz"
