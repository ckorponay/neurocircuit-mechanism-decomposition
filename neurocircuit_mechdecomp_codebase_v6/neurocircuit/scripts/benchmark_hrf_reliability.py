"""rsHRF split-half shape/timing sensitivity on already-cleaned BOLD.

Each half is independently standardized, filtered and fit by rsHRF.
Columns across runs are batched only for CLI efficiency. Invalid fits
and insufficient detected events are retained as flags, not imputed.
This does not establish true HRF precision: temporal nonstationarity,
shorter acquisitions and endogenous event selection also affect agreement.
"""
from __future__ import annotations
import argparse,csv,json,os,subprocess
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from neurocircuit.atlas.public150 import rois150
from neurocircuit.data.public import subject_split
from neurocircuit.scripts.benchmark_empirical import load_records


def audit(runs,out,*,split_seed=0,min_events=3,batch_runs=3,executable="rsHRF"):
    paths=sorted(Path(runs).glob("*.npz"));ids=[r.roi_id for r in rois150()]
    rec,hrs=load_records(paths,"neural",ids)
    splits=subject_split(rec,seed=split_seed)
    tr=rec[0].tr_seconds
    if any(not np.isclose(r.tr_seconds,tr) for r in rec):
        raise ValueError("use a single TR")
    L=min(r.timeseries.shape[-1]//2 for r in rec)
    if L<40:raise ValueError("insufficient samples in each half")
    R=len(ids);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    kernels=[];events=[];valid=[]
    for first in range(0,len(rec),batch_runs):
        group=rec[first:first+batch_runs]
        d=out/f"batch-{first:04d}";d.mkdir()
        # Do not join the two halves along time; each gets its own columns.
        stacked=np.concatenate([r.timeseries[:,s:s+L].T for r in group
                                for s in (0,r.timeseries.shape[-1]-L)],axis=1)
        inp=d/"halves.txt";np.savetxt(inp,stacked,delimiter=",",fmt="%.9g")
        cmd=[executable,str(inp),str(d),"--no-bids","--TR",str(tr),
             "--estimation","canon2dd","--n_jobs","1"]
        with (d/"rsHRF.log").open("w") as f:
            subprocess.run(cmd,env={**os.environ,"MPLBACKEND":"Agg","QT_QPA_PLATFORM":"offscreen"},
                           stdout=f,stderr=subprocess.STDOUT,check=True)
        z=loadmat(d/"halves_hrf_deconv.mat",simplify_cells=True)
        stride=int(round(tr/float(z["para"]["dt"])))
        if not np.isclose(stride*float(z["para"]["dt"]),tr):raise ValueError("invalid HRF grid")
        h=np.asarray(z["hrfa"])[::stride].T.reshape(len(group),2,R,-1)
        n=np.asarray(z["event_number"]).reshape(len(group),2,R)
        norm=np.abs(h).sum(-1,keepdims=True)
        good=np.isfinite(h).all(-1)&(norm[...,0]>1e-8)&(n>=min_events)&(h.max(-1)>0)
        normed=np.divide(h,norm,out=np.zeros_like(h),where=good[...,None])
        kernels.append(normed);events.append(n);valid.append(good)
        print("rsHRF halves",first+len(group),"/",len(rec),flush=True)
    h=np.concatenate(kernels);n=np.concatenate(events);good=np.concatenate(valid)
    pair=good.all(1)
    l1=np.abs(h[:,0]-h[:,1]).sum(-1);peak=np.abs(h[:,0].argmax(-1)-h[:,1].argmax(-1))*tr
    l1[~pair]=np.nan;peak[~pair]=np.nan
    full=np.stack([v.numpy() for v in hrs])
    np.savez_compressed(out/"half_hrf.npz",roi_ids=np.array(ids),split=np.array(splits),tr=tr,
        half_kernel=h,half_events=n,half_valid=good,pair_valid=pair,l1_distance=l1,
        peak_difference_seconds=peak,full_kernel=full)
    train=np.array(splits)=="train"
    # No participant identifiers in written aggregate summaries.
    rows=[]
    for i,r in enumerate(rois150()):
        p=pair[train,i];v=l1[train,i][p];peakv=peak[train,i][p]
        rows.append(dict(roi_id=r.roi_id,group=r.group,n_train=int(train.sum()),
            valid_train_pairs=int(p.sum()),median_l1=float(np.median(v)) if len(v) else None,
            mean_l1=float(np.mean(v)) if len(v) else None,
            peak_disagreement_fraction=float((peakv>0).mean()) if len(v) else None,
            peak_difference_median_seconds=float(np.median(peakv)) if len(v) else None))
    with (out/"hrf_reliability_by_roi.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for s in ("train","validation","test","all"):
        a=np.ones(len(splits),dtype=bool) if s=="all" else np.array(splits)==s
        p=pair[a];l=l1[a][p];pk=peak[a][p]
        summary.append(dict(split=s,scans=int(a.sum()),half_frames=L,TR=tr,min_events=min_events,
            valid_pairs=int(p.sum()),total_pairs=int(p.size),valid_fraction=float(p.mean()),
            median_half_events=float(np.median(n[a])),median_l1=float(np.median(l)),
            median_peak_difference_seconds=float(np.median(pk)),
            different_peak_fraction=float((pk>0).mean()),
            peak_difference_ge4s_fraction=float((pk>=4).mean())))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (out/"config.json").write_text(json.dumps(dict(split_seed=split_seed,min_events=min_events,batch_runs=batch_runs,
        run_count=len(rec),roi_count=R,TR=tr,half_frames=L),indent=2))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",required=True);p.add_argument("--out-dir",required=True)
    p.add_argument("--min-events",type=int,default=3);p.add_argument("--batch-runs",type=int,default=3)
    p.add_argument("--split-seed",type=int,default=0)
    p.add_argument("--executable",default="rsHRF")
    a=p.parse_args();audit(a.runs,a.out_dir,split_seed=a.split_seed,min_events=a.min_events,
                          batch_runs=a.batch_runs,executable=a.executable)
