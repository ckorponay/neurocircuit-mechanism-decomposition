"""Propagate training split-half HRF disagreements into fixed-circuit inference.

This is an empirical scenario ensemble, not a posterior over HRFs. For each
held-out scan, add/subtract half the difference between two separately fitted
HRFs from a training donor, then renormalize. Invalid donor regions receive
no perturbation, and their availability is reported. Circuit parameters
and learned Q/R remain fixed; fitted pathway uncertainty is not measured.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from neurocircuit.atlas.public150 import rois150
from neurocircuit.scripts.benchmark_empirical import make_model,load_records,_norm
from neurocircuit.data.public import subject_split,contiguous_window
from neurocircuit.inference.regularized_hrf import infer_joint_cg


def perturbations(base,half,valid,donors):
    """Return normalized nominal and paired empirical perturbations."""
    v=[base.copy()]
    for donor in donors:
        delta=np.where(valid[donor,:,None],(half[donor,0]-half[donor,1])*.5,0.)
        for sign in (-1.,1.):
            h=base+sign*delta
            gain=np.abs(h).sum(-1,keepdims=True)
            good=(gain[...,0]>1e-6)&(h.max(-1)>0)
            v.append(np.where(good[:,None],h/np.maximum(gain,1e-6),base))
    return v


def run(runs,model_dir,half_file,out,*,donors=3,seed=0,steps=300,draws=3):
    mdir=Path(model_dir);cfg=json.loads((mdir/"config.json").read_text())
    if "noise_calibration" not in cfg:raise ValueError("need a calibrated empirical model")
    ids=[r.roi_id for r in rois150()]
    paths=sorted(Path(runs).glob("*.npz"));records,hrs=load_records(paths,"neural",ids)
    split=subject_split(records,seed=cfg["split_seed"])
    # This is an exact matched-cohort audit; never silently reorder donor HRFs.
    if [str(p) for p in paths]!=cfg["paths"] or split!=cfg["splits"]:raise ValueError("model/run mismatch")
    z=np.load(half_file,allow_pickle=False)
    if z["roi_ids"].tolist()!=ids or z["split"].tolist()!=split:
        raise ValueError("split-half HRF identity/split mismatch")
    full=np.stack([v.numpy() for v in hrs])
    np.testing.assert_allclose(full,z["full_kernel"],atol=1e-6)
    half=z["half_kernel"];valid=z["pair_valid"]
    train=np.flatnonzero(np.array(split)=="train")
    rng=np.random.default_rng(seed)
    selected=rng.choice(train,size=min(donors,len(train)),replace=False)
    model=make_model(cfg["architecture"],cfg["seed"])
    checkpoint=torch.load(mdir/"model.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"]);model.eval()
    route=torch.tensor(checkpoint["routing_mask"]);dyn=torch.tensor(checkpoint["dynamics_mask"])
    q=torch.tensor(cfg["noise_calibration"]["process_var"]);r=torch.tensor(cfg["noise_calibration"]["observation_var"])
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows=[];roi_rows=[];tr=records[0].tr_seconds
    torch.manual_seed(seed)
    for i,s in enumerate(split):
        if s=="train":continue
        rec=records[i];win=contiguous_window(rec,0,max(48,4+10))
        raw=torch.tensor(rec.timeseries[:,win],dtype=torch.float32)[None];y=_norm(raw)
        h_scenarios=perturbations(hrs[i].numpy(),half,valid,selected)
        means=[];variances=[];predictions=[];converged=[]
        anchor=raw.shape[-1]*3//4;prefix=_norm(raw,anchor)
        for h in h_scenarios:
            h=torch.tensor(h,dtype=y.dtype)
            kw=dict(hrf_kernel=h,tr_seconds=tr,dynamics_mask=dyn,observation_var=r,process_var=q,n_steps=steps)
            est=infer_joint_cg(model,y,route,posterior_draws=draws,antithetic=True,**kw)
            converged.extend(v["converged"] for v in est["history"]+est["posterior_history"])
            means.append(est["x_hat"][0].numpy())
            variances.append(est["posterior_samples"][:,0].var(0,unbiased=False).numpy())
            pre=infer_joint_cg(model,prefix[...,:anchor],route,**kw)
            converged.extend(v["converged"] for v in pre["history"])
            with torch.no_grad():
                x=pre["x_hat"]
                future=model.rollout(x,route,steps=6,tr_seconds=tr,dynamics_mask=dyn,max_lag_seconds=6.)
                yhat=model.observe_latent(torch.cat((x,future),-1),hrf_kernel=h,tr_seconds=tr)["y_hat"][...,-6:]
                predictions.append(yhat.numpy())
        # Exclude initial and terminal HRF-length frames in this comparison.
        trim=hrs[i].shape[-1]-1;sl=slice(trim,-trim)
        means=np.stack(means);within=np.mean(variances,axis=0);between=means.var(0)
        w=within[:,sl].mean(1);b=between[:,sl].mean(1)
        frac=b/np.maximum(w+b,1e-12)
        pp=np.stack(predictions);target=prefix[...,anchor:anchor+6].numpy()
        mse=lambda a:float(np.mean((a-target)**2))
        rows.append(dict(split=s,scenarios=len(means),valid_donor_fraction=float(valid[selected].mean()),
            conditional_latent_variance_mean=float(w.mean()),hrf_sensitivity_variance_mean=float(b.mean()),
            median_hrf_fraction=float(np.median(frac)),nominal_prefix_mse=mse(pp[0]),
            ensemble_prefix_mse=mse(pp.mean(0)),
            scenario_forecast_mse_sd=float(np.std([mse(v) for v in pp])),
            cg_converged=sum(converged),cg_solves=len(converged)))
        for j,roi in enumerate(ids):
            roi_rows.append(dict(split=s,roi_id=roi,conditional_variance=float(w[j]),
                                 hrf_scenario_variance=float(b[j]),hrf_fraction=float(frac[j])))
        print("HRF sensitivity",i,s,"median HRF fraction",np.median(frac),flush=True)
    def write(name,rr):
        with (out/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
    write("summary.csv",rows);write("roi_variance.csv",roi_rows)
    (out/"config.json").write_text(json.dumps(dict(donors=len(selected),seed=seed,draws=draws,
                            estimator=cfg["estimator"],scenario_definition="plus/minus half donor HRF difference"),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--runs",required=True)
    p.add_argument("--model-dir",required=True);p.add_argument("--half-file",required=True)
    p.add_argument("--out-dir",required=True);p.add_argument("--donors",type=int,default=3)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--steps",type=int,default=300)
    p.add_argument("--draws",type=int,default=3)
    a=p.parse_args();torch.set_num_threads(1)
    run(a.runs,a.model_dir,a.half_file,a.out_dir,donors=a.donors,seed=a.seed,steps=a.steps,draws=a.draws)
