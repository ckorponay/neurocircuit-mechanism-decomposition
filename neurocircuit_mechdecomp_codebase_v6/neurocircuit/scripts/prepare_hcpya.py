"""Extract matched FIX and existing FIX+sLFO-cleaned CBGTC time series and rsHRF.

Strict HCP 2-mm grid, common finite/nonconstant voxels, complete contiguous
runs. Outputs remain local. No RAPIDTIDE rerun or template interpolation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import nibabel as nib
import numpy as np

from neurocircuit.atlas.cbgtc_v1 import canonical_rois
from neurocircuit.data.public import save_run
from neurocircuit.data.schema import TimeseriesRecord
from neurocircuit.preprocessing.parcel_hemodynamics import estimate_rshrf
from neurocircuit.scripts.hcpya_manifest import read_manifest
from neurocircuit.scripts.hcpya_tom_manifest import SOURCE as TOM_SOURCE, read_censor, longest_span


def extract_pair(fix_path, clean_path, atlas_path, labels, *, brain_mask=None,
                 expected_frames=1200, tr=.72, trim=20, stop=None, min_coverage=.8, min_voxels=3):
    stop=expected_frames if stop is None else int(stop)
    atlas=nib.load(str(atlas_path))
    a=np.asarray(atlas.dataobj)
    if a.ndim!=3 or set(np.unique(a))!={0,*labels}:
        raise ValueError("Atlas label set differs from canonical schema")
    def check(img):
        if img.shape!=(*a.shape,expected_frames) or not np.allclose(img.affine,atlas.affine,atol=1e-3,rtol=0):
            raise ValueError(f"Expected exact atlas grid and {expected_frames} frames; got {img.shape}, {img.affine}")
        units=img.header.get_xyzt_units()[1]
        if units not in ("sec","msec","usec","unknown"):
            raise ValueError(f"Invalid time units: {units}")
        header_tr=img.header.get_zooms()[3]*{"sec":1,"msec":.001,"usec":1e-6,"unknown":1}[units]
        if not np.isclose(header_tr,tr,atol=1e-4):
            raise ValueError(f"Expected TR {tr}, got {header_tr} ({units})")
        return units
    mask=a>0
    if brain_mask:
        m=nib.load(str(brain_mask))
        if m.shape!=a.shape or not np.allclose(m.affine,atlas.affine,rtol=0,atol=1e-3):
            raise ValueError("Brain mask not on exact atlas grid")
        mask &= np.asarray(m.dataobj)>0
    idx=np.flatnonzero(mask.ravel())
    # Keep only atlas voxels in memory. Sequential time chunks for .nii.gz.
    def load(path):
        img=nib.load(str(path),keep_file_open=True)
        units=check(img)
        x=np.empty((len(idx),stop-trim),np.float32)
        for i in range(trim,stop,32):
            end=min(i+32,stop)
            block=np.asarray(img.dataobj[...,i:end],dtype=np.float32)
            x[:,i-trim:end-trim]=block.reshape(-1,end-i)[idx]
        return x,units
    if not 0<=trim<stop<=expected_frames or not 0<min_coverage<=1 or min_voxels<1:
        raise ValueError("Invalid extraction settings")
    y,uy=load(clean_path)
    x,ux=load(fix_path) if fix_path else (y,uy)
    good=np.isfinite(x).all(1)&np.isfinite(y).all(1)
    good &= (np.std(x,axis=1)>1e-8)&(np.std(y,axis=1)>1e-8)
    region=a.ravel()[idx]
    xx=[];yy=[];qc=[]
    for label in labels:
        n=int((a==label).sum())
        keep=(region==label)&good
        k=int(keep.sum())
        row=dict(label=int(label),atlas_voxels=n,common_voxels=k,coverage=k/n)
        if k<min_voxels or k/n<min_coverage:
            raise ValueError(f"Insufficient common coverage: {row}")
        qc.append(row)
        xx.append(x[keep].mean(0));yy.append(y[keep].mean(0))
    xx,yy=np.asarray(xx,np.float32),np.asarray(yy,np.float32)
    if (xx.std(1)<=1e-8).any() or (yy.std(1)<=1e-8).any():
        raise ValueError("Constant ROI mean after extraction")
    return xx,yy,qc,dict(fix_time_units=ux,clean_time_units=uy,brain_mask_used=bool(brain_mask))


def prepare(row, atlas, out, *, rshrf="rsHRF", n_jobs=1):
    labels=list(range(1,165));ids=[r.roi_id for r in canonical_rois()]
    if len(ids)!=164: raise RuntimeError("Expected validated 164-region CBGTC schema")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    key=f'{row["subject_id"]}_{row["run_id"]}'
    final=out/key
    if final.exists(): raise FileExistsError(f"{final}: already prepared; do not overwrite")
    stage=Path(tempfile.mkdtemp(prefix=f".{key}.",dir=out))
    try:
        tom=row["cleaned_source"]==TOM_SOURCE
        start,stop=20,1200
        if tom:
            valid=read_censor(row["censor"])
            start,stop=longest_span(valid)
            if ((start,stop)!=(int(row["span_start"]),int(row["span_stop"])) or
                stop-start<int(row["minimum_span_frames"])):
                raise ValueError("Censor vector/window changed since manifest; rerun inventory")
            pre=row["pre_rapidtide"] or None
        else:
            pre=row["fix"]
        x,y,qc,meta=extract_pair(pre,row["cleaned"],atlas,labels,
            brain_mask=row.get("brain_mask") or None,trim=start,stop=stop)
        atlas_sha=hashlib.sha256(Path(atlas).read_bytes()).hexdigest()
        motion=None
        if row.get("motion_rms"):
            m=np.loadtxt(row["motion_rms"])
            if m.ndim==1 and len(m)==1200 and np.isfinite(m).all():
                motion=float(m[start:stop].mean())
        runmeta=dict(**meta,atlas="cbgtc_v1",atlas_sha256=atlas_sha,cleaned_source=row["cleaned_source"],
                     discarded_initial_frames=20,source_frames=1200,mean_hcp_relative_rms=motion,
                     motion_censoring=tom,window_start=start,window_stop=stop,
                     paired_pre_rapidtide=bool(pre))
        if tom:
            runmeta["pre_rapidtide_time_units"]=runmeta.pop("fix_time_units") if pre else None
            runmeta.update(legacy_preprocessing="AFNI TomMethod, 6mm smoothing, bandpass .01-.1 Hz, censor ZERO, no FIX",
                censor_sha256=hashlib.sha256(Path(row["censor"]).read_bytes()).hexdigest(),
                censored_retained_run_frames=sum(1-v for v in valid[20:]),
                selected_window_policy="longest contiguous uncensored span after initial 20 TRs")
        records=[]
        inputs=[("clean",y,"voxel_rapidtide_cleaned")]
        if pre:
            inputs.insert(0,("pre_rapidtide" if tom else "fix",x,"afni_tommethod" if tom else "fix_cleaned"))
        for name,arr,proc in inputs:
            rec=TimeseriesRecord(subject_id=row["subject_id"],visit_id=row["session"],run_id=row["run_id"],
                dataset="HCP-YA",tr_seconds=.72,timeseries=arr,roi_ids=ids,
                metadata=dict(**runmeta,processing=proc))
            save_run(stage/f"{name}.npz",rec);records.append(rec)
        hp=estimate_rshrf(records[-1],stage/"clean"/"rshrf",executable=rshrf,n_jobs=n_jobs)
        with np.load(hp,allow_pickle=False) as z:
            events=np.asarray(z["event_number"]).reshape(-1)
            if len(events)!=164 or not np.isfinite(events).all() or (events<1).any():
                raise ValueError("Missing parcel HRF events")
            for i,r in enumerate(qc):
                r.update(roi_id=ids[i],hrf_events=float(events[i]))
        with (stage/"coverage.tsv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(qc[0]),delimiter="\t");w.writeheader();w.writerows(qc)
        (stage/"qc.json").write_text(json.dumps(dict(**runmeta,minimum_coverage=min(r["coverage"] for r in qc),
            low_event_rois=sum(r["hrf_events"]<3 for r in qc)),indent=2)+"\n")
        # Rename a completed directory; incomplete results are never published.
        stage.rename(final)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    print(f"Prepared {key}: 164 parcels, {stop-start} contiguous frames, rsHRF complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True);p.add_argument("--task-index",type=int,required=True)
    p.add_argument("--atlas",required=True);p.add_argument("--out-dir",required=True)
    p.add_argument("--rshrf",default="rsHRF");p.add_argument("--n-jobs",type=int,default=1)
    a=p.parse_args();rows=read_manifest(a.manifest)
    if not 0<=a.task_index<len(rows):raise ValueError("Task index outside manifest")
    prepare(rows[a.task_index],a.atlas,a.out_dir,rshrf=a.rshrf,n_jobs=a.n_jobs)

if __name__=="__main__":main()
