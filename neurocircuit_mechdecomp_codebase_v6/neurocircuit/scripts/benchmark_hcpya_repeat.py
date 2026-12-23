"""HCP-YA four-run group fit and independent REST1/REST2 validation.

Subject splits, not family splits: exploratory feasibility only. Both phase
encodings per source session are fitted from the same train-only group model.
Target prefix forecasts transfer source-session HRFs, never target-run HRFs.
Input derivatives were retrospectively cleaned over the complete acquisition.
"""
from __future__ import annotations
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
import torch

from neurocircuit.data.public import contiguous_window,load_run
from neurocircuit.inference.noise_calibration import calibrate_spectra
from neurocircuit.receiver import FAMILIES, StriatalReceiver, cross_session_error
from neurocircuit.inference.regularized_hrf import infer_joint_cg
from neurocircuit.scripts.benchmark_empirical import (
    atlas_spec,fit,load_records,make_model,_norm,_np,_write_csv,_mse,
    project_baseline_radius_,baseline_companion_radius,CIRCUIT_MODES,verify_circuit_mode)
from neurocircuit.scripts.hcpya_manifest import read_manifest
from neurocircuit.scripts.hcpya_tom_manifest import SOURCE as TOM_SOURCE
from neurocircuit.training.losses import latent_dynamics_loss
from neurocircuit.utils.solver_policy import CG_PRECONDITIONERS, checkpoint_preconditioner, solve_cg


def manifest_paths(manifest,prepared):
    rows=read_manifest(manifest)
    paths=[Path(prepared)/f'{r["subject_id"]}_{r["run_id"]}'/"clean.npz" for r in rows]
    missing=[str(p) for p in paths if not p.is_file() or not (p.parent/"clean"/"rshrf"/"hrf.npz").is_file()]
    if missing:
        raise ValueError(f"{len(missing)} missing runs; do not silently shrink cohort. Example: {missing[0]}")
    for row,p in zip(rows,paths):
        rec=load_run(p)
        tom=row["cleaned_source"]==TOM_SOURCE
        expected=int(row["span_frames"]) if tom else 1180
        if tom and (not rec.metadata.get("motion_censoring") or
                    rec.metadata.get("window_start")!=int(row["span_start"]) or
                    rec.metadata.get("window_stop")!=int(row["span_stop"])):
            raise ValueError(f"Legacy scan censor-window mismatch: {p}")
        if (rec.subject_id!=row["subject_id"] or rec.run_id!=row["run_id"] or
            rec.visit_id!=row["session"] or rec.dataset!="HCP-YA" or
            rec.metadata.get("cleaned_source")!=row["cleaned_source"] or
            rec.timeseries.shape!=(164,expected) or not np.isclose(rec.tr_seconds,.72)):
            raise ValueError(f"Manifest record mismatch: {p}")
    hashes={load_run(p).metadata.get("atlas_sha256") for p in paths}
    if len(hashes)!=1 or None in hashes:
        raise ValueError("Expected one exact atlas build across runs")
    return paths


def fingerprints(left,right):
    """Rowwise similarity and rank-one ID; undefined for constant features."""
    def norm(a):
        a=a-a.mean(1,keepdims=True)
        n=np.linalg.norm(a,axis=1,keepdims=True)
        return a/np.where(n>1e-12,n,np.nan)
    sim=norm(left)@norm(right).T
    if len(left)<2 or not np.isfinite(sim).all():
        return dict(n_subjects=len(left),matched_r=None,unmatched_r=None,
                    identification_accuracy=None)
    matched=np.diag(sim);other=sim[~np.eye(len(sim),dtype=bool)]
    # Ties count as non-identification, not arbitrarily assigned first match.
    identify=(sim==sim.max(1,keepdims=True)).sum(1)==1
    return dict(n_subjects=len(left),matched_r=float(matched.mean()),unmatched_r=float(other.mean()),
                identification_accuracy=float(np.mean(identify & (sim.argmax(1)==np.arange(len(sim))))))


def icc_absolute(left,right):
    """Two-way single-measure absolute agreement ICC(A,1), per feature."""
    x=np.stack([left,right],axis=1)
    n,k=x.shape[:2]
    if n<3:return np.full(x.shape[2],np.nan)
    grand=x.mean((0,1));rows=x.mean(1);cols=x.mean(0)
    msr=k*((rows-grand)**2).sum(0)/(n-1)
    msc=n*((cols-grand)**2).sum(0)/(k-1)
    mse=((x-rows[:,None]-cols[None,:]+grand)**2).sum((0,1))/((n-1)*(k-1))
    den=msr+(k-1)*mse+k*(msc-mse)/n
    return np.divide(msr-mse,den,out=np.full_like(den,np.nan),where=den>1e-15)


@torch.no_grad()
def receiver_model(group, receiver, gain, route, dyn, tr, limit):
    """Intervene only on the group kernel. Preserve all delays and A."""
    model = copy.deepcopy(group)
    coeff = model.transformer.persistent.coefficients
    coeff.mul_(coeff.new_tensor(receiver.multipliers(gain))[..., None])
    radius = baseline_companion_radius(model, route, dyn, tr)
    if not np.isfinite(radius) or radius > limit + 1e-5:
        raise RuntimeError("Receiver intervention failed radius check, refusing global rescaling")
    return model


def repeat(checkpoint,out,*,steps=80,lr=1e-4,map_steps=100,refresh=10,forecast_frames=16,
           receiver_penalty=None):
    if min(steps,map_steps,refresh,forecast_frames)<1 or lr<=0:raise ValueError("Invalid repeat settings")
    # Only load checkpoints created by the trusted local group fit.
    ck=torch.load(checkpoint,map_location="cpu",weights_only=False);cfg=ck["config"]
    if cfg["atlas"]!="cbgtc_v1" or cfg["architecture"]!="persistent":
        raise ValueError("Expected 164-region persistent checkpoint")
    ids=cfg["roi_ids"];mode=cfg["mode"]
    preconditioner=checkpoint_preconditioner(cfg)
    circuit_mode=cfg.get("circuit_mode","anatomical")
    paths=list(map(Path,cfg["paths"]));records,hrs=load_records(paths,mode,ids)
    splits=cfg["splits"];tr=records[0].tr_seconds
    route,dyn=map(torch.tensor,(ck["routing_mask"],ck["dynamics_mask"]))
    rois,masks=atlas_spec("cbgtc_v1",circuit_mode)
    if [r.roi_id for r in rois]!=ids or not all(np.array_equal(a,b) for a,b in zip(masks,(route,dyn))):
        raise ValueError("Checkpoint schema/mask mismatch")
    st=[i for i,r in enumerate(rois) if r.group=="S"]
    group=make_model("persistent",cfg["seed"],len(ids),circuit_mode);group.load_state_dict(ck["model_state_dict"]);group.eval()
    verify_circuit_mode(group,route,dyn,circuit_mode)
    kw=dict(tr_seconds=tr,max_lag_seconds=6.,dynamics_mask=dyn)
    burn=max(4,int(np.ceil(6/tr)))
    windows=[contiguous_window(r,cfg["max_frames"],max(48,burn+10)) for r in records]
    raw=[torch.tensor(r.timeseries[:,w])[None] for r,w in zip(records,windows)]
    data=[_norm(z) for z in raw]
    noise=cfg.get("noise_calibration")
    if mode=="neural" and not noise:raise ValueError("Use calibrated neural estimator for repeat")
    q=torch.tensor(noise["process_var"]) if noise else None
    obs=torch.tensor(noise["observation_var"]) if noise else None
    train=[i for i,s in enumerate(splits) if s=="train"]
    numerator=sum((data[i][...,:-1]*data[i][...,1:]).sum((0,2)) for i in train)
    denominator=sum(data[i][...,:-1].square().sum((0,2)) for i in train)
    ar=numerator/denominator.clamp_min(1e-8)
    ri,ci=np.triu_indices(len(ids),1)
    rm=_np(route).astype(bool)
    # A is [target,source], unlike the graph's [source,target] convention.
    dm=_np(dyn).T.astype(bool)
    if circuit_mode=="anatomical":
        dm[:100,:100]=True  # includes low-rank cortical background
    np.fill_diagonal(dm,True)
    anchors=group.transformer.persistent.anchor_lag_seconds
    def features(model):
        with torch.no_grad():
            c=_np(model.transformer.persistent.effective_kernel(route,anchors))
            a=_np(model.ssm.continuous_matrices(dyn)[0])
        mass=c.sum(-1)
        lag=np.divide((c*_np(anchors)).sum(-1),mass,out=np.full_like(mass,np.nan),where=mass>1e-8)
        return dict(kernel=c[rm].reshape(-1),mass=mass[rm],lag=lag[rm],recurrent=a[dm])
    base=features(group)
    receiver = None
    if receiver_penalty is not None:
        if mode != "neural" or circuit_mode != "anatomical" or not 0 <= receiver_penalty < 1:
            raise ValueError("Receiver requires anatomical neural fit and penalty in [0,1)")
        receiver = StriatalReceiver(rois, rm, base["mass"], receiver_penalty)
        base["receiver_log_gain"] = np.zeros(len(st))
    base["fc"]=np.mean([np.corrcoef(_np(data[i][0]))[ri,ci] for i in train],axis=0)
    if noise:
        base["hrf"]=_np(torch.stack([hrs[i] for i in train]).mean(0)).reshape(-1)
        base["process_var"]=_np(q)
        base["observation_var"]=_np(obs)
    def infer(model,z,h,draws=0):
        if mode=="bold":return z,None
        model.eval()
        result=solve_cg(infer_joint_cg,model,z,route,hrf_kernel=h,n_steps=2*map_steps,
          preconditioner=preconditioner,context="repeat adaptation" if draws else "repeat forecast",
          process_var=q,observation_var=obs,posterior_draws=draws,antithetic=True,**kw)
        return result["x_hat"].detach(),result
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rs,rt=np.where(rm);at,asrc=np.where(dm)
    np.savez_compressed(out/"feature_index.npz",roi_ids=ids,route_source=rs,route_target=rt,
                        recurrent_source=asrc,recurrent_target=at,fc_i=ri,fc_j=ci,
                        lag_anchor_seconds=_np(anchors))
    if receiver is not None:
        np.savez_compressed(out/"receiver_index.npz", roi_ids=ids, families=FAMILIES,
                            sources=receiver.sources, targets=receiver.targets,
                            source_family=receiver.families, reference_mass=receiver.reference)
    subjects={s:sorted({r.subject_id for r,t in zip(records,splits) if t==s})
              for s in ("validation","test")}
    forecast=[];reliability=[];profile=[]
    transfer=[]
    for split,ss in subjects.items():
        fs={}
        for sid in ss:
            days={d:[i for i,(r,t) in enumerate(zip(records,splits))
                if t==split and r.subject_id==sid and r.visit_id==d] for d in ("REST1","REST2")}
            if any(len(v)!=2 for v in days.values()):
                raise ValueError("Expected two runs per session for each held-out subject")
            factors = {}
            for day,src in days.items():
                target=days["REST2" if day=="REST1" else "REST1"]
                model=copy.deepcopy(group)
                opt=torch.optim.Adam(model.parameters(),lr=lr)
                cache={};rng=np.random.default_rng(np.random.SeedSequence(
                    [cfg["seed"],int(sid),1 if day=="REST1" else 2]))
                loss_history=[];solver_history=[]
                for step in range(steps):
                    i=src[step%2]
                    if i not in cache or step%(2*refresh)<2:
                        torch.manual_seed(int(rng.integers(1,2**31)))
                        x,est=infer(model,data[i],hrs[i] if noise else None,draws=1 if noise else 0)
                        cache[i]=est["posterior_samples"].flatten(0,1).detach() if noise else x
                        if noise:solver_history.extend(est["history"]+est.get("posterior_history",[]))
                    model.train();opt.zero_grad()
                    v,details=latent_dynamics_loss(model,cache[i],route,burn_in=burn,return_details=True,**kw)
                    if noise:
                        weight=1/q
                        v=(details["residual"][...,burn:].square()*weight[None,:,None]).mean()/weight.mean()
                    if not torch.isfinite(v):raise RuntimeError("Nonfinite repeat loss")
                    loss_history.append(float(v.detach()))
                    v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step();model.project_routing_()
                    if (step+1)%20==0 or step==steps-1:
                        project_baseline_radius_(model,route,dyn,tr,cfg["radius_limit"] or .98)
                model.eval()
                verify_circuit_mode(model,route,dyn,circuit_mode)
                feature=features(model)
                feature["fc"]=np.mean([np.corrcoef(_np(data[i][0]))[ri,ci] for i in src],axis=0)
                h=None
                if noise:
                    h=torch.stack([hrs[i] for i in src]).mean(0)
                    h=h/h.abs().sum(1,keepdim=True).clamp_min(1e-8)
                    if (h.abs().sum(1)<.99).any():raise ValueError("Degenerate transferred HRF")
                    # Independent session spectra are diagnostics only; use train-only Q/R in fits.
                    cal=calibrate_spectra(_np(torch.cat([data[i] for i in src])),_np(torch.stack([hrs[i] for i in src])))
                    feature["hrf"]=_np(h).reshape(-1)
                    feature["process_var"]=cal.process_var
                    feature["observation_var"]=cal.observation_var
                models = [("group", group), ("individual", model)]
                if receiver is not None:
                    factors[day] = receiver.fit(feature["mass"])
                    gain = factors[day]["receiver_log_gain"]
                    if not np.isfinite(gain).any():
                        raise ValueError("No supported receiver targets")
                    feature["receiver_log_gain"] = gain
                    np.savez_compressed(out/f"{sid}_{day}_receiver.npz", **factors[day])
                    models.append(("receiver", receiver_model(
                        group, receiver, gain, route, dyn, tr, cfg["radius_limit"] or .98)))
                fs[sid,day]=feature
                np.savez_compressed(out/f"{sid}_{day}.npz",**feature)
                profile.append(dict(split=split,subject=sid,source_session=day,
                             radius=baseline_companion_radius(model,route,dyn,tr),
                             first_loss=loss_history[0],last_loss=loss_history[-1],
                             solver_converged_fraction=float(np.mean([h["converged"] for h in solver_history])) if solver_history else None,
                             solver_max_relative_residual=max((h["relative_residual"] for h in solver_history),default=None)))
                for i in target:
                    for anchor in sorted({raw[i].shape[-1]//2,raw[i].shape[-1]*3//4}):
                        if anchor<=burn or anchor+forecast_frames>raw[i].shape[-1]:continue
                        z=_norm(raw[i],anchor);y=z[...,anchor:anchor+forecast_frames]
                        prev=z[...,anchor-1:anchor]
                        ap=prev*ar[None,:,None]**torch.arange(1,forecast_frames+1)[None,None,:]
                        row=dict(split=split,subject=sid,source_session=day,target_run=records[i].run_id,
                                 anchor=anchor,horizon_seconds=tr*forecast_frames,
                                 persistence_mse=_mse(prev.expand_as(y),y),ar_mse=_mse(ap,y),
                                 striatum_ar_mse=_mse(ap[:,st],y[:,st]))
                        for name,m in models:
                            xp,est=infer(m,z[...,:anchor],h)
                            if est:
                                row[name+"_solver_converged"]=all(v["converged"] for v in est["history"])
                                row[name+"_solver_relative_residual"]=max(v["relative_residual"] for v in est["history"])
                            with torch.no_grad():
                                xf=m.rollout(xp,route,steps=forecast_frames,**kw)
                                pred=xf if mode=="bold" else m.observe_latent(torch.cat((xp,xf),-1),
                                        hrf_kernel=h,tr_seconds=tr)["y_hat"][...,-forecast_frames:]
                            row[name+"_mse"]=_mse(pred,y)
                            row["striatum_"+name+"_mse"]=_mse(pred[:,st],y[:,st])
                        forecast.append(row)
                print(split,sid,day,"complete",flush=True)
            if receiver is not None:
                for score in cross_session_error(factors["REST1"], factors["REST2"]):
                    transfer.append(dict(split=split, **score))
            _write_csv(out/"forecast.csv",forecast);_write_csv(out/"profiles.csv",profile)
        for name in next(iter(fs.values())) if fs else []:
            L,R=[np.stack([fs[s,d][name] for s in ss]) for d in ("REST1","REST2")]
            # Exclude undefined zero-mass lag edges; report retained feature counts.
            valid=np.isfinite(L).all(0)&np.isfinite(R).all(0)&np.isfinite(base[name])
            L,R=L[:,valid],R[:,valid]
            if not L.shape[1]:continue
            centered=base[name][valid]
            corr=fingerprints(L-centered,R-centered) if len(ss)>1 else fingerprints(L,R)
            icc=icc_absolute(L,R)
            reliability.append(dict(split=split,feature=name,features_retained=L.shape[1],features_total=len(valid),
                median_icc=float(np.nanmedian(icc)) if np.isfinite(icc).any() else None,**corr))
            np.savez_compressed(out/f"{split}_{name}_icc.npz",icc=icc,valid=valid)
    if receiver is not None:
        summary = []
        for split in subjects:
            for family in FAMILIES:
                scores = [v for v in transfer if v["split"]==split and v["family"]==family]
                summary.append(dict(split=split, family=family, n_subjects=len(scores),
                    target_pairs=sum(v["target_pairs"] for v in scores),
                    **{k:float(np.mean([v[k] for v in scores])) if scores else None
                       for k in ("neutral_mae","receiver_mae")}))
        _write_csv(out/"receiver_transfer.csv",summary)
    _write_csv(out/"reliability.csv",reliability)
    (out/"config.json").write_text(json.dumps(dict(checkpoint=str(checkpoint),mode=mode,steps=steps,
        lr=lr,map_steps=map_steps,refresh=refresh,forecast_frames=forecast_frames,preconditioner=preconditioner,circuit_mode=circuit_mode,
        receiver_penalty=receiver_penalty, split_scope="subject_only",hrf_transfer="source_session_to_target",roi_ids=ids),indent=2)+"\n")


def summarize(repeat_dir):
    """Aggregate locally at the subject level; no participant identifiers."""
    root=Path(repeat_dir)
    with (root/"forecast.csv").open() as f:rows=list(csv.DictReader(f))
    metrics=("group_mse","individual_mse","ar_mse","persistence_mse",
             "striatum_group_mse","striatum_individual_mse","striatum_ar_mse")
    if rows and "receiver_mse" in rows[0]:
        metrics += ("receiver_mse", "striatum_receiver_mse")
    output={}
    for split in ("validation","test"):
        by_sid={}
        for r in rows:
            if r["split"]==split:by_sid.setdefault(r["subject"],[]).append(r)
        n=len(by_sid)
        if n<3:
            output[split]=dict(n_subjects=n,note="Too few subjects for aggregate interpretation")
            continue
        vals=np.stack([[np.mean([float(r[k]) for r in rs]) for k in metrics] for rs in by_sid.values()])
        if not np.isfinite(vals).all():raise ValueError("Nonfinite forecast metrics")
        output[split]=dict(n_subjects=n,mean_mse=dict(zip(metrics,vals.mean(0).tolist())),
            individual_beats_group_fraction=float(np.mean(vals[:,1]<vals[:,0])),
            individual_beats_ar_fraction=float(np.mean(vals[:,1]<vals[:,2])),
            striatum_individual_beats_group_fraction=float(np.mean(vals[:,5]<vals[:,4])))
    with (root/"reliability.csv").open() as f:
        output["reliability"]=[{k:v for k,v in r.items()} for r in csv.DictReader(f) if int(r["n_subjects"])>=3]
    print(json.dumps(output,indent=2))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("group");g.add_argument("--manifest",required=True);g.add_argument("--prepared",required=True)
    g.add_argument("--out-dir",required=True);g.add_argument("--mode",choices=("bold","neural"),required=True)
    g.add_argument("--max-frames",type=int,default=400);g.add_argument("--steps",type=int,default=180)
    g.add_argument("--map-steps",type=int,default=100);g.add_argument("--threads",type=int,default=2)
    g.add_argument("--preconditioner",choices=CG_PRECONDITIONERS,default="diagonal",
                   help="Static neural joint CG solver; recorded in checkpoint for repeat")
    g.add_argument("--circuit-mode",choices=CIRCUIT_MODES,default="anatomical")
    r=sub.add_parser("repeat");r.add_argument("--checkpoint",required=True);r.add_argument("--out-dir",required=True)
    r.add_argument("--steps",type=int,default=80);r.add_argument("--map-steps",type=int,default=100)
    r.add_argument("--forecast-frames",type=int,default=16);r.add_argument("--threads",type=int,default=2)
    r.add_argument("--receiver-penalty", type=float, default=None,
                   help="Opt in to shared striatal gain and receiver-only forecast, e.g. 0.15")
    z=sub.add_parser("summarize");z.add_argument("--repeat-dir",required=True)
    a=p.parse_args()
    if a.command=="summarize":
        summarize(a.repeat_dir);return
    torch.set_num_threads(a.threads)
    if a.command=="group":
        paths=manifest_paths(a.manifest,a.prepared)
        fit(paths,a.out_dir,arch="persistent",mode=a.mode,steps=a.steps,max_frames=a.max_frames,
            atlas="cbgtc_v1",estimator="joint_calibrated" if a.mode=="neural" else "joint_cg",
            map_steps=a.map_steps,max_baseline_radius=.98,radius_refresh=20,forecast=False,
            preconditioner=a.preconditioner,circuit_mode=a.circuit_mode)
    else:repeat(a.checkpoint,a.out_dir,steps=a.steps,map_steps=a.map_steps,forecast_frames=a.forecast_frames,
                receiver_penalty=a.receiver_penalty)

if __name__=="__main__":main()
