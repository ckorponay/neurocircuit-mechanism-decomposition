"""Fixed-checkpoint numerical convergence sweep, train/validation only.

Compare the original diagonal CG preconditioner with the experimental
parcel-temporal block preconditioner, for both the conditional MAP and a
matched posterior draw. No training, no test-subject access, no participant
IDs or latent arrays in the aggregate summary. Not a mechanism benchmark.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from neurocircuit.data.public import contiguous_window
from neurocircuit.inference.regularized_hrf import infer_joint_cg
from neurocircuit.scripts.benchmark_empirical import (
    atlas_spec, load_records, make_model, _norm, _mse, _write_csv, verify_circuit_mode)


@torch.no_grad()
def diagnose(checkpoint, out, *, budgets=(40,100,200,400),
             methods=("diagonal","temporal_block"), runs_per_split=2,
             frames=0, precision="float32", threads=4):
    if min(budgets)<1 or runs_per_split<1 or frames<0 or threads<1:
        raise ValueError("Invalid convergence sweep")
    torch.set_num_threads(threads)
    # Only load a trusted local NMD checkpoint.
    ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
    cfg=ck["config"]
    if (cfg["atlas"]!="cbgtc_v1" or cfg["mode"]!="neural" or
        cfg["architecture"]!="persistent" or not cfg.get("noise_calibration")):
        raise ValueError("Expected calibrated static persistent HCP-YA neural checkpoint")
    circuit_mode=cfg.get("circuit_mode","anatomical")
    ids=cfg["roi_ids"];rois,masks=atlas_spec("cbgtc_v1",circuit_mode)
    route,dyn=map(torch.tensor,(ck["routing_mask"],ck["dynamics_mask"]))
    if [r.roi_id for r in rois]!=ids or not all(np.array_equal(a,b) for a,b in zip(masks,(route,dyn))):
        raise ValueError("Checkpoint atlas/mask mismatch")
    selected=[]
    for split in ("train","validation"):
        cand=[i for i,s in enumerate(cfg["splits"]) if s==split]
        n=min(len(cand),runs_per_split)
        if n:
            selected.extend((split,cand[j]) for j in np.linspace(0,len(cand)-1,num=n,dtype=int))
    if not selected:raise ValueError("No train/validation scans")
    paths=[Path(cfg["paths"][i]) for _,i in selected]
    records,hrs=load_records(paths,"neural",ids)
    model=make_model("persistent",cfg["seed"],len(ids),circuit_mode)
    model.load_state_dict(ck["model_state_dict"]);model.eval()
    verify_circuit_mode(model,route,dyn,circuit_mode)
    dtype=torch.float64 if precision=="float64" else torch.float32
    model=model.to(dtype=dtype)
    noise=cfg["noise_calibration"]
    q=torch.tensor(noise["process_var"],dtype=dtype)
    r=torch.tensor(noise["observation_var"],dtype=dtype)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for scan,((split,_),rec,h) in enumerate(zip(selected,records,hrs)):
        n_frames=frames or cfg["max_frames"]
        win=contiguous_window(rec,n_frames,48)
        y=_norm(torch.tensor(rec.timeseries[:,win],dtype=dtype)[None]);h=h.to(dtype)
        scan_results=[]
        for method in methods:
            for n in budgets:
                torch.manual_seed(cfg["seed"]+10000+scan)
                t0=time.perf_counter()
                res=infer_joint_cg(model,y,route,dynamics_mask=dyn,hrf_kernel=h,
                    tr_seconds=rec.tr_seconds,process_var=q,observation_var=r,
                    regularization=cfg["regularization"],dynamics_weight=cfg["dynamics_weight"],
                    n_steps=n,posterior_draws=1,antithetic=True,preconditioner=method)
                elapsed=time.perf_counter()-t0
                mi=res["history"][-1];di=res["posterior_history"][-1]
                row=dict(split=split,scan=scan,frames=y.shape[-1],method=method,budget=n,
                    precision=precision,map_iter=mi["iterations"],map_residual=mi["relative_residual"],
                    map_converged=mi["converged"],draw_iter=di["iterations"],
                    draw_residual=di["relative_residual"],draw_converged=di["converged"],
                    reconstruction_mse=float(res["observation"]["residual"].square().mean()),
                    runtime_sec=elapsed)
                scan_results.append((row,res["x_hat"].clone(),res["posterior_samples"][0].clone()))
                print(f"{split} scan{scan} {method} {n}: MAP {mi['relative_residual']:.3g}, draw {di['relative_residual']:.3g}, {elapsed:.2f}s",flush=True)
        # Compare numerical states with the lowest-residual solution among
        # tested methods. If no method converged this is not a certified reference.
        a=min(scan_results,key=lambda x:x[0]["map_residual"])
        b=min(scan_results,key=lambda x:x[0]["draw_residual"])
        for row,x,z in scan_results:
            row.update(map_reference_converged=a[0]["map_converged"],draw_reference_converged=b[0]["draw_converged"],
                relative_map_difference=float((x-a[1]).norm()/a[1].norm().clamp_min(1e-12)),
                relative_sample_difference=float((z-b[2]).norm()/b[2].norm().clamp_min(1e-12)))
            rows.append(row)
        _write_csv(out/"solver_metrics.csv",rows)
    summary=[]
    for method in methods:
        for n in budgets:
            rs=[r for r in rows if r["method"]==method and r["budget"]==n]
            summary.append(dict(method=method,budget=n,n_scans=len(rs),precision=precision,
                map_converged_fraction=float(np.mean([v["map_converged"] for v in rs])),
                draw_converged_fraction=float(np.mean([v["draw_converged"] for v in rs])),
                max_map_residual=max(v["map_residual"] for v in rs),
                max_draw_residual=max(v["draw_residual"] for v in rs),
                median_runtime_sec=float(np.median([v["runtime_sec"] for v in rs])),
                max_relative_map_difference=max(v["relative_map_difference"] for v in rs),
                max_relative_sample_difference=max(v["relative_sample_difference"] for v in rs)))
    _write_csv(out/"solver_summary.csv",summary)
    # Anonymous noise-range diagnostics: this is not a matrix condition number.
    ratio=q/r
    (out/"config.json").write_text(json.dumps(dict(frames=frames,budgets=list(budgets),
        precision=precision,methods=list(methods),runs_per_split=runs_per_split,
        process_observation_ratio_min=float(ratio.min()),
        process_observation_ratio_max=float(ratio.max()),
        splits_used=["train","validation"]),indent=2)+"\n")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True);p.add_argument("--out-dir",required=True)
    p.add_argument("--iterations",type=int,nargs="+",default=[40,100,200,400])
    p.add_argument("--methods",nargs="+",choices=("diagonal","temporal_block"),default=["diagonal","temporal_block"])
    p.add_argument("--runs-per-split",type=int,default=2);p.add_argument("--frames",type=int,default=0)
    p.add_argument("--precision",choices=("float32","float64"),default="float32")
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    diagnose(a.checkpoint,a.out_dir,budgets=a.iterations,methods=a.methods,
             runs_per_split=a.runs_per_split,frames=a.frames,precision=a.precision,threads=a.threads)

if __name__=="__main__":main()
