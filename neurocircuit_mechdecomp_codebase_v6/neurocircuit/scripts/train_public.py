"""Small student-friendly training driver; BOLD prediction is NOT neural inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from neurocircuit.atlas.cbgtc_v1 import canonical_roi_ids,build_routing_mask,build_dynamics_mask
from neurocircuit.atlas.public150 import rois150,masks150
from neurocircuit.data.public import load_run,contiguous_window,subject_split
from neurocircuit.inference.alternating import infer_latent_and_drive_alternating
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.training.losses import latent_dynamics_loss
from neurocircuit.utils.seed import seed_all


def atlas_graph(name,within_subcortical=False):
    if name=="public150":
        return [r.roi_id for r in rois150()],*masks150(within_subcortical)
    if name=="cbgtc_v1":
        if within_subcortical:
            raise ValueError("within-subcortical edges are only defined and tested for public150")
        return canonical_roi_ids(),build_routing_mask(),build_dynamics_mask()
    raise ValueError(name)


# BOLD-mode defaults come from a 5-fold participant cross-validation on 120 Open-fMIND
# participants (six sites): lr 1e-3, keeping the epoch with the lowest validation MSE
# (best epochs 17-22), gave 3.4% lower held-out one-step MSE than the train-fitted AR(1).
# The earlier lr 1e-4 for 2 epochs barely moved the weights and was 0.5% worse than AR(1).
# Neural mode keeps its pilot settings until they are tested there; each of its training
# steps and validation passes also runs E-step inference, so epochs cost far more.
# Within-subcortical edges (public150 only): adding the 642 within-structure subcortical
# pairs to the dynamics mask lowered held-out MSE by a further 0.3% in the same
# cross-validation (lower on 72% of participants), mostly in striatum. Adding them to the
# routing mask as well made no difference.
# Whole runs (max_frames 0) in BOLD mode: training on full runs instead of 128-frame
# windows lowered held-out MSE on full runs by 1.0% in the same cross-validation (lower on
# 77% of participants). Best epochs moved later (mostly 36-39), hence up to 50 epochs.
# Neural mode keeps 128 frames, since its E-step inference cost grows with run length.
TRAINING_DEFAULTS={"bold":dict(lr=1e-3,epochs=50,select_best_epoch=True,within_subcortical_edges=True,
                               max_frames=0),
                   "neural":dict(lr=1e-4,epochs=2,select_best_epoch=False,within_subcortical_edges=False,
                                 max_frames=128)}
RIDGE_GRID=(1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1.,3.)
# How the model's input parcels are formed: the run's stored parcel series (mean); a fixed
# gray-matter weighting of each cortical parcel's voxels (gm, the same weights as
# prepare_public bids --voxel-weights gm); or a learned pooling of its voxels with static
# per-voxel weights or weights that also change every frame. All but mean read the voxels
# saved by prepare_public bids --save-voxels. Targets stay the stored parcel series.
# In a 5-fold participant cross-validation on 40 AOMIC participants (two TRs), held-out
# one-step MSE fell by 1.0% with gm and by 3.8% with learned (lower for all 40), or by
# 2.5% when learned used voxel statistics from earlier frames only (--past-voxel-stats
# 30; see docs/PUBLIC_DATA_V3_5.md). learned-dynamic was no better than learned. Off by
# default: they need voxelwise derivatives, which Open-fMIND does not share.
PARCEL_POOLING=("mean","gm","learned","learned-dynamic")


def fit_ridge_var1(series,groups,lambdas=RIDGE_GRID):
    """Ridge VAR(1), x(t+1) = W.T x(t) with every region as a source, one fit per group.

    series are [R,T] arrays; returns {group: {lam: W [R_source,R_target]}}. The penalty
    is lam*n*I, with n the number of transitions in the group, so lam is per sample.
    """
    stats={}
    for x,g in zip(series,groups):
        a,b=x[:,:-1],x[:,1:]
        xx,xy,n=stats.get(g,(0.,0.,0))
        stats[g]=(xx+a@a.T,xy+a@b.T,n+a.shape[1])
    return {g:{lam:np.linalg.solve(xx+lam*n*np.eye(len(xx)),xy) for lam in lambdas}
            for g,(xx,xy,n) in stats.items()}


def fit_public(paths,out,*,atlas="public150",mode="bold",epochs=None,seed=0,
               max_frames=None,max_lag_seconds=6.,map_steps=25,outer_steps=2,
               d_model=24,interaction_dim=8,device="cpu",architecture="v3.5",
               temporal_kernel_size=5,drop_initial_frames=0,lr=None,
               select_best_epoch=None,within_subcortical_edges=None,global_low_rank_rank=0,
               parcel_pooling="mean",past_voxel_stats=0.):
    """Train on the training subjects and evaluate every run.

    epochs, lr, select_best_epoch, within_subcortical_edges and max_frames default per mode
    (TRAINING_DEFAULTS); within_subcortical_edges defaults off for cbgtc_v1.
    global_low_rank_rank > 0 adds a shared all-region low-rank term to the SSM (off by
    default: ranks 1 and 3 did not improve held-out MSE on Open-fMIND). With
    select_best_epoch, validation runs are scored after every epoch and the saved model
    holds the epoch with the lowest mean validation one-step MSE. Validation runs never
    update the weights.

    Any parcel_pooling but "mean" (BOLD mode) feeds the model a weighting of each run's
    voxels (voxel_path(run), from prepare_public bids --save-voxels): "gm" weights every
    voxel of a cortical parcel by its stored gray-matter fraction; "learned" learns the
    weights with the model, starting from the run's own parcels; "learned-dynamic" also
    lets them change every frame. Predictions are still scored against the stored parcel
    series, so metrics and baselines stay comparable with "mean". The learned modes'
    voxel statistics summarize the whole run, including the frames being predicted;
    past_voxel_stats > 0 (seconds) instead computes them from earlier frames only,
    updated every past_voxel_stats seconds (see voxel_pooling.pooling_inputs).
    """
    if parcel_pooling not in PARCEL_POOLING:
        raise ValueError(f"parcel_pooling must be one of {PARCEL_POOLING}")
    if parcel_pooling!="mean" and mode!="bold":
        raise ValueError("Voxel-based parcel pooling is only defined for BOLD mode")
    if not np.isfinite(past_voxel_stats) or past_voxel_stats<0:
        raise ValueError("past_voxel_stats must be >= 0 seconds")
    if past_voxel_stats and parcel_pooling not in ("learned","learned-dynamic"):
        raise ValueError("past_voxel_stats applies to learned parcel pooling only")
    if architecture not in ("v3.5","v4") or temporal_kernel_size < 1:
        raise ValueError("Invalid architecture or temporal kernel")
    v4=architecture=="v4"
    kernel=temporal_kernel_size if v4 else 1
    def history_burn(r):
        return max(int(np.ceil(max_lag_seconds/r.tr_seconds)),kernel-1)
    if mode not in ("bold","neural"):
        raise ValueError("Invalid run configuration")
    defaults=TRAINING_DEFAULTS[mode]
    epochs=defaults["epochs"] if epochs is None else epochs
    lr=defaults["lr"] if lr is None else lr
    if select_best_epoch is None:
        select_best_epoch=defaults["select_best_epoch"]
    if max_frames is None:
        max_frames=defaults["max_frames"]
    if within_subcortical_edges is None:
        within_subcortical_edges=defaults["within_subcortical_edges"] and atlas=="public150"
    if (epochs<1 or not np.isfinite(lr) or lr<=0 or map_steps<1 or outer_steps<1
            or global_low_rank_rank<0 or max_frames<0):
        raise ValueError("Invalid run configuration")
    if drop_initial_frames<0:
        raise ValueError("drop_initial_frames must be >= 0")
    seed_all(seed)
    ids,routing,dynamics=atlas_graph(atlas,within_subcortical_edges)
    paths=list(map(Path,paths))
    records=[load_run(p) for p in paths]
    if not records:
        raise ValueError("No runs")
    for r in records:
        r.validate(ids)
    splits=subject_split(records,seed=seed)
    min_len=lambda r: max(24,history_burn(r)+3)
    windows=[contiguous_window(r,max_frames,min_len(r),
                               drop_initial=drop_initial_frames) for r in records]
    # Entire selected run/segment is standardized for offline retrospective modeling;
    # this is not claimed to be a real-time forecasting evaluation.
    data=[]
    for r,w in zip(records,windows):
        x=r.timeseries[:,w].astype(np.float32)
        sd=x.std(axis=1,keepdims=True)
        if np.any(sd<=1e-8):
            raise ValueError(f"Constant parcel: {r.run_id}")
        data.append(torch.as_tensor((x-x.mean(axis=1,keepdims=True))/sd,device=device)[None])
    model=NeurocircuitMechDecomp(n_regions=len(ids),n_cortical_regions=100,
        cortical_low_rank_rank=8,d_model=d_model,lag_interaction_dim=interaction_dim,
        lag_embedding_mode="seconds",max_lag_seconds=max_lag_seconds,
        attention_mode="edge_conditioned_sparse",legacy_oldest_first=False,
        ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
        include_systemic_observation=False,input_coupling="diagonal" if v4 else "low_rank",
        temporal_kernel_size=kernel,global_low_rank_rank=global_low_rank_rank).to(device)
    route=torch.as_tensor(routing,device=device)
    dyn=torch.as_tensor(dynamics,device=device)
    pooling,pool_inputs,feature_names,fixed_inputs=None,[],None,None
    if parcel_pooling=="gm":
        from neurocircuit.data.voxels import load_voxels,voxel_path
        fixed_inputs=[]
        for p,r,w in zip(paths,records,windows):
            pv=load_voxels(voxel_path(p),r)
            if "gm" not in pv.features:
                raise ValueError(f"No gray-matter fractions (gm) in {voxel_path(p)}")
            # Cortical regions are C_* in both atlases. Subcortical parcels keep the run's
            # own weights, as with prepare_public bids --voxel-weights gm.
            cortical=np.array([str(k).startswith("C_") for k in pv.roi_ids])[pv.parcel]
            x=pv.parcel_series(np.where(cortical,pv.features["gm"],pv.weight))[:,w].astype(np.float32)
            sd=x.std(axis=1,keepdims=True)
            if np.any(sd<=1e-8):
                raise ValueError(f"Constant gray-matter-weighted parcel: {r.run_id}")
            fixed_inputs.append(torch.as_tensor((x-x.mean(axis=1,keepdims=True))/sd,device=device)[None])
    elif parcel_pooling!="mean":
        from neurocircuit.data.voxels import load_voxels,voxel_path
        from neurocircuit.models.voxel_pooling import LearnedParcelPooling,pooling_inputs
        for p,r,w in zip(paths,records,windows):
            every=max(3,int(round(past_voxel_stats/r.tr_seconds))) if past_voxel_stats else 0
            tensors,names=pooling_inputs(load_voxels(voxel_path(p),r),w,device,stats_every=every)
            if feature_names not in (None,names):
                raise ValueError(f"Voxel features differ between runs: {feature_names} vs {names}")
            feature_names=names
            pool_inputs.append(tensors)
        pooling=LearnedParcelPooling(len(ids),len(feature_names),
                                     dynamic=parcel_pooling=="learned-dynamic").to(device)
    params=list(model.parameters())+([] if pooling is None else list(pooling.parameters()))
    opt=torch.optim.Adam(params,lr=lr)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    train=[i for i,s in enumerate(splits) if s=="train"]
    validation=[i for i,s in enumerate(splits) if s=="validation"]
    hrs=[]
    if mode=="neural":
        for path,r in zip(paths,records):
            if r.metadata.get("processing") not in ("parcel_rapidtide_cleaned","voxel_rapidtide_cleaned"):
                raise ValueError("Neural mode requires vascular-cleaned BOLD and matched rsHRF, not raw BOLD")
            hp=path.parent/path.stem/"rshrf"/"hrf.npz"
            with np.load(hp,allow_pickle=False) as z:
                if (z["roi_ids"].tolist()!=ids or not np.isclose(float(z["tr_seconds"]),r.tr_seconds)
                    or any(str(z[k].item())!=str(getattr(r,k)) for k in
                        ("run_id","dataset","subject_id","visit_id"))
                    or str(z["observation"].item())!="vascular_cleaned"):
                    raise ValueError(f"HRF identity/order/TR mismatch: {hp}")
                h=z["hrf_kernel"]
                if h.ndim!=2 or h.shape[0]!=len(ids) or not np.isfinite(h).all() or not np.allclose(np.abs(h).sum(1),1,atol=1e-4):
                    raise ValueError("Invalid normalized HRF")
                hrs.append(torch.as_tensor(h,dtype=torch.float32,device=device))

    def pooled_input(i):
        """Run i as the model sees it under learned pooling, rescaled like data[i]."""
        x=pooling(**pool_inputs[i])
        x=x-x.mean(1,keepdim=True)
        return (x/x.std(1,keepdim=True,correction=0).clamp_min(1e-8))[None]

    def estimate(i):
        if mode=="bold":
            if fixed_inputs is not None:
                return fixed_inputs[i],None
            if pooling is None:
                return data[i],None
            # Gradients reach the pooling only while training.
            with torch.set_grad_enabled(model.training):
                return pooled_input(i),None
        r=records[i]
        # Inference optimizes states; model weights are unchanged on held-out runs.
        result=infer_latent_and_drive_alternating(model,data[i],route,tr_seconds=r.tr_seconds,
            hrf_kernel=hrs[i],max_lag_seconds=max_lag_seconds,dynamics_mask=dyn,
            n_outer_steps=outer_steps,map_steps_first=map_steps,map_steps_refine=map_steps)
        return result["x_hat"].detach(),result

    def scoring_target(i,x):
        """What run i's predictions are scored against: in BOLD mode its stored parcel
        series (equal to x unless the input is a learned pooling), else the states x."""
        return data[i] if mode=="bold" else x

    def loss(i,x):
        return latent_dynamics_loss(model,x,route,dynamics_mask=dyn,
            tr_seconds=records[i].tr_seconds,max_lag_seconds=max_lag_seconds,return_details=True,
            burn_in=history_burn(records[i]) if v4 else 0,
            target=None if parcel_pooling=="mean" else data[i])

    def validation_mse():
        # The "dynamics_mse" reported below, averaged over validation runs.
        model.eval()
        values=[]
        for i in validation:
            x,_=estimate(i)
            with torch.no_grad():
                _,detail=loss(i,x)
            burn=history_burn(records[i])
            values.append(float(torch.mean((detail["prediction"][:,:,burn:]-scoring_target(i,x)[:,:,1+burn:])**2)))
        return float(np.mean(values))

    def snapshot():
        copy=lambda m:None if m is None else {k:v.detach().clone() for k,v in m.state_dict().items()}
        return copy(model),copy(pooling)

    # Fit a diagonal AR coefficient on train participants only (per TR group).
    ar={}
    if mode=="bold":
        for i in train:
            tr=round(records[i].tr_seconds,6)
            x=data[i][0]
            a,b=x[:,:-1],x[:,1:]
            num,den=(a*b).sum(1),(a*a).sum(1)
            old=ar.get(tr,(torch.zeros_like(num),torch.zeros_like(den)))
            ar[tr]=(old[0]+num,old[1]+den)
        ar={k:n/d.clamp_min(1e-8) for k,(n,d) in ar.items()}

    # Ridge VAR(1) baselines on train participants only: one fit per TR group (like the
    # AR(1)) and one pooled over TRs. The ridge strength is the grid value with the lowest
    # mean validation MSE, scored on the same frames as every other metric.
    var1={}
    if mode=="bold":
        series={i:data[i][0].cpu().numpy().astype(np.float64) for i in range(len(records))}
        def var1_mse(W,i):
            x,burn=series[i],history_burn(records[i])
            return float(np.mean((W.T@x[:,burn:-1]-x[:,1+burn:])**2))
        for name,group in (("var1_pooled",lambda i:"all"),
                           ("var1",lambda i:round(records[i].tr_seconds,6))):
            fits=fit_ridge_var1([series[i] for i in train],[group(i) for i in train])
            scored=[i for i in validation if group(i) in fits]
            curve={lam:float(np.mean([var1_mse(fits[group(i)][lam],i) for i in scored]))
                   for lam in RIDGE_GRID} if scored else {}
            # No validation run at a training TR: reuse the pooled fit's ridge strength.
            lam=min(curve,key=curve.get) if curve else var1["var1_pooled"]["lambda"]
            var1[name]={"lambda":lam,"validation_mse_by_lambda":curve,"group":group,
                        "W":{g:f[lam] for g,f in fits.items()}}

    history,validation_history,best=[],[],None
    rng=np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        losses=[]
        for i in rng.permutation(train):
            x,_=estimate(i)
            opt.zero_grad()
            val,_=loss(i,x)
            if not torch.isfinite(val):
                raise RuntimeError("Nonfinite training loss")
            val.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            losses.append(float(val.detach()))
        history.append(float(np.mean(losses)))
        line=f"{mode} epoch {epoch+1}/{epochs}: {history[-1]:.6g}"
        if select_best_epoch:
            validation_history.append(validation_mse())
            if not np.isfinite(validation_history[-1]):
                raise RuntimeError("Nonfinite validation MSE")
            if best is None or validation_history[-1]<best[0]:
                best=(validation_history[-1],epoch+1,snapshot())
            line+=f", validation MSE {validation_history[-1]:.6g}"
        print(line,flush=True)
    selected_epoch=epochs
    if select_best_epoch:
        model.load_state_dict(best[2][0])
        if pooling is not None:
            pooling.load_state_dict(best[2][1])
        selected_epoch=best[1]
        print(f"keeping epoch {selected_epoch} (lowest validation MSE {best[0]:.6g})",flush=True)

    model.eval()
    results=[]
    for i,(r,split) in enumerate(zip(records,splits)):
        x,est=estimate(i)
        with torch.no_grad():
            _,detail=loss(i,x)
            # Ignore zero-padded lag history for metric calculation.
            burn=history_burn(r)
            y=scoring_target(i,x)
            target=y[:,:,1+burn:]
            prediction=detail["prediction"][:,:,burn:]
            mse=lambda a,b:float(torch.mean((a-b)**2))
            metrics={"dynamics_mse":mse(prediction,target)}
            if parcel_pooling!="mean":
                # Mean over regions of the correlation between pooled input and stored parcels.
                metrics["pooled_input_correlation"]=float((x*y).mean(-1).mean())
            if mode=="bold":
                # Baselines always use the stored parcel series.
                previous=y[:,:,burn:-1]
                metrics["persistence_mse"]=mse(previous,target)
                coefficient=ar.get(round(r.tr_seconds,6))
                metrics["train_ar1_mse"]=None if coefficient is None else mse(previous*coefficient[None,:,None],target)
                for name,v in var1.items():
                    W=v["W"].get(v["group"](i))
                    metrics[f"train_{name}_mse"]=None if W is None else var1_mse(W,i)
            else:
                metrics["vascular_cleaned_bold_reconstruction_mse"]=float((est["observation"]["residual"]**2).mean())
                # Offline inferred states, not independently measured neural truth.
                np.savez_compressed(out/f"latent-{i:05d}.npz",x_hat=x[0].cpu().numpy(),
                                    roi_ids=np.asarray(ids),tr_seconds=r.tr_seconds,
                                    A_d=est["A_d"].cpu().numpy(),B_d=est["B_d"].cpu().numpy(),
                                    B_c=model.ssm.input_matrix().cpu().numpy(),
                                    A_c=model.ssm.effective_A_continuous(dyn).cpu().numpy(),
                                    **{k:est["transformer"][k][0].detach().cpu().numpy()
                                       for k in ("edge_mass","edge_drive_mean","edge_drive_rms","edge_lag_centroid_seconds",
                                                 "edge_lag_peak_seconds","edge_lag_concentration")})
            results.append({"path":str(paths[i]),"dataset":r.dataset,"subject":r.subject_id,
                 "run":r.run_id,"split":split,"tr_seconds":r.tr_seconds,
                 "window":[windows[i].start,windows[i].stop],**metrics})
    # Held-out means over runs where every baseline exists (per-TR fits need a training
    # run at the same TR). Validation chose the epoch and ridge strengths; test did not.
    summary={}
    if mode=="bold":
        cols={"model":"dynamics_mse","persistence":"persistence_mse","ar1":"train_ar1_mse",
              "var1":"train_var1_mse","var1_pooled":"train_var1_pooled_mse"}
        names={"ar1":"AR(1)","var1":"ridge VAR(1)","var1_pooled":"pooled ridge VAR(1)"}
        for split in ("validation","test"):
            rows=[m for m in results if m["split"]==split and all(m[c] is not None for c in cols.values())]
            if not rows:
                continue
            mean={k:float(np.mean([m[c] for m in rows])) for k,c in cols.items()}
            summary[split]={"n_runs":len(rows),**{f"{k}_mse":v for k,v in mean.items()},
                **{f"model_skill_vs_{k}_pct":100*(1-mean["model"]/mean[k]) for k in names}}
            print(f"{split} ({len(rows)} runs): model MSE {mean['model']:.4f}; "+"; ".join(
                f"{label} {mean[k]:.4f} (model {summary[split][f'model_skill_vs_{k}_pct']:+.1f}%)"
                for k,label in names.items()),flush=True)
    config=dict(atlas=atlas,mode=mode,epochs=epochs,lr=lr,select_best_epoch=select_best_epoch,
                seed=seed,max_frames=max_frames,
                max_lag_seconds=max_lag_seconds,d_model=d_model,interaction_dim=interaction_dim,
                map_steps=map_steps,outer_steps=outer_steps,architecture=architecture,
                temporal_kernel_size=kernel,input_coupling="diagonal" if v4 else "low_rank",
                drop_initial_frames=drop_initial_frames,within_subcortical_edges=within_subcortical_edges,
                global_low_rank_rank=global_low_rank_rank,parcel_pooling=parcel_pooling,
                past_voxel_stats=past_voxel_stats)
    checkpoint={"model_state_dict":model.state_dict(),"config":config,
                "selected_epoch":selected_epoch,"roi_ids":ids,
                "routing_mask":routing,"dynamics_mask":dynamics}
    if pooling is not None:
        checkpoint.update(pooling_state_dict=pooling.state_dict(),pooling_feature_names=feature_names)
    torch.save(checkpoint,out/"model.pt")
    report={"mode":mode,"interpretation":("Offline BOLD one-step prediction; not inferred neural signals"
        if mode=="bold" else "Exploratory alternating E/M inference on vascular-cleaned BOLD, not validated neural recovery"),
        "config":config,"training_loss":history,
        "validation_mse":validation_history if select_best_epoch else None,
        "selected_epoch":selected_epoch,
        "baselines":{name:{"lambda":v["lambda"],"validation_mse_by_lambda":v["validation_mse_by_lambda"]}
                     for name,v in var1.items()},
        "summary":summary,"runs":results}
    if pooling is not None:
        report["pooling"]={"feature_names":feature_names,
            "dynamic_gain":pooling.dynamic_gain.tolist() if pooling.dynamic else None}
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",required=True)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--atlas",choices=["public150","cbgtc_v1"],default="public150")
    p.add_argument("--mode",choices=["bold","neural"],default="bold")
    p.add_argument("--architecture",choices=["v3.5","v4"],default="v3.5")
    p.add_argument("--temporal-kernel-size",type=int,default=5)
    by_mode=lambda key: ", ".join(f"{v[key]} in {m} mode" for m,v in TRAINING_DEFAULTS.items())
    p.add_argument("--epochs",type=int,default=None,
        help=f"Maximum training epochs (default: {by_mode('epochs')})")
    p.add_argument("--lr",type=float,default=None,
        help=f"Adam learning rate (default: {by_mode('lr')})")
    p.add_argument("--select-best-epoch",action=argparse.BooleanOptionalAction,default=None,
        help="Save the epoch with the lowest mean validation one-step MSE instead of the "
             f"last epoch (default: {by_mode('select_best_epoch')})")
    p.add_argument("--within-subcortical-edges",action=argparse.BooleanOptionalAction,default=None,
        help="Add within-structure subcortical edges (e.g. striatum-striatum) to the dynamics "
             f"mask; public150 only (default: {by_mode('within_subcortical_edges')})")
    p.add_argument("--global-low-rank-rank",type=int,default=0,
        help="Rank of a shared all-region low-rank term in the SSM dynamics (default: 0, off)")
    p.add_argument("--parcel-pooling",choices=PARCEL_POOLING,default="mean",
        help="Model input: each run's stored parcels (mean), or a weighting of its voxels "
             "from prepare_public bids --save-voxels: by gray-matter fraction in cortical "
             "parcels (gm), learned per voxel (learned), or learned and changing every frame "
             "(learned-dynamic). Predictions are still scored against the stored parcels "
             "(default: mean)")
    p.add_argument("--past-voxel-stats",type=float,default=0.,metavar="SECONDS",
        help="Learned pooling only: compute each frame's voxel statistics from earlier "
             "frames only, updated every SECONDS (e.g. 30), so no input looks ahead; the "
             "first SECONDS of a run get none. 0 (default): from the whole run, including "
             "the frames being predicted")
    p.add_argument("--max-frames",type=int,default=None,
        help=f"Frames kept per run, 0 for the whole run (default: {by_mode('max_frames')})")
    p.add_argument("--drop-initial-frames",type=int,default=0,
        help="Discard this many leading frames per run (non-steady-state/T1 "
             "equilibration volumes) before windowing and per-run rescaling. "
             "Leading frames only, so the retained segment stays regularly sampled.")
    p.add_argument("--max-lag-seconds",type=float,default=6.)
    p.add_argument("--map-steps",type=int,default=25)
    p.add_argument("--outer-steps",type=int,default=2)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    fit_public(sorted(Path(a.runs).glob("*.npz")),a.out_dir,atlas=a.atlas,mode=a.mode,
         epochs=a.epochs,lr=a.lr,select_best_epoch=a.select_best_epoch,
         seed=a.seed,max_frames=a.max_frames,max_lag_seconds=a.max_lag_seconds,
         map_steps=a.map_steps,outer_steps=a.outer_steps,device=a.device,
         architecture=a.architecture,temporal_kernel_size=a.temporal_kernel_size,
         drop_initial_frames=a.drop_initial_frames,within_subcortical_edges=a.within_subcortical_edges,
         global_low_rank_rank=a.global_low_rank_rank,parcel_pooling=a.parcel_pooling,
         past_voxel_stats=a.past_voxel_stats)

if __name__=="__main__":
    main()
