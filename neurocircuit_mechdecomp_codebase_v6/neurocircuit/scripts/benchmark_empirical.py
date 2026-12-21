"""Experimental matched empirical NMD comparison on public150 portable runs.

No subject phenotypes or inferred disease mechanisms. Neural mode uses
retrospectively calibrated, vascular-cleaned BOLD and matched external HRFs.
The conditional-prefix forecast never sees the future BOLD values during
state inference, but preprocessing/HRF calibration may use the entire scan.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch

from neurocircuit.atlas.public150 import rois150, masks150
from neurocircuit.data.public import load_run, subject_split, contiguous_window
from neurocircuit.inference.alternating import infer_latent_and_drive_alternating
from neurocircuit.inference.coupled_map import infer_latent_states_coupled
from neurocircuit.inference.regularized_hrf import infer_ridge, infer_joint_cg
from neurocircuit.inference.noise_calibration import calibrate_spectra,bounded_variances,posterior_moments
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.training.losses import latent_dynamics_loss
from neurocircuit.utils.seed import seed_all
from neurocircuit.utils.solver_policy import CG_PRECONDITIONERS, validate_preconditioner, solve_cg

ARCHS=("v3.5","v4","persistent","gated")
CIRCUIT_MODES=("anatomical","independent")


def candidates():
    """Small exploratory candidates; not a claim of synaptic gating anatomy."""
    rois=rois150(); idx={r.roi_id:i for i,r in enumerate(rois)}
    out=[]
    for h in ("L","R"):
        ofc=[i for i,r in enumerate(rois) if r.hemisphere==h and "Limbic_OFC" in str(r.source_label)]
        motor=[i for i,r in enumerate(rois) if r.hemisphere==h and "_SomMot_" in str(r.source_label)]
        for i in ofc:
            for target in ("NAcShell","NAcCore"):
                for mod in (f"A_{h}_Med",f"H_{h}_HeadM"):
                    out.append((idx[mod],i,idx[f"S_{h}_{target}"]))
        for i in motor:
            for target in ("PutVP","PutDP"):
                out.append((idx[f"Th_{h}_VAi"],i,idx[f"S_{h}_{target}"]))
    return out


def _np(x): return x.detach().cpu().numpy()


def _norm(x, stop=None):
    z=x[...,:stop]
    sd=z.std(-1,keepdims=True)
    if (sd<=1e-8).any():
        raise ValueError("Constant parcel in chosen normalization interval")
    return (x-z.mean(-1,keepdims=True))/sd


def _mse(x,y): return float((x-y).square().mean())


def _write_csv(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader();w.writerows(rows)


def load_records(paths,mode,ids):
    records=[load_run(p) for p in paths]
    hrs=[]
    for path,r in zip(paths,records):
        r.validate(ids)
        if mode!="neural":continue
        if r.metadata.get("processing") not in ("parcel_rapidtide_cleaned","voxel_rapidtide_cleaned"):
            raise ValueError("Neural mode requires vascular-cleaned BOLD")
        hp=path.parent/path.stem/"rshrf"/"hrf.npz"
        with np.load(hp,allow_pickle=False) as z:
            if (z["roi_ids"].tolist()!=ids or not np.isclose(float(z["tr_seconds"]),r.tr_seconds)
                or str(z["observation"].item())!="vascular_cleaned"
                or any(str(z[k].item())!=str(getattr(r,k)) for k in ("run_id","dataset","subject_id","visit_id"))):
                raise ValueError(f"HRF identity/order/TR mismatch: {hp}")
            h=z["hrf_kernel"]
            if (h.ndim!=2 or h.shape[0]!=len(ids) or not np.isfinite(h).all()
                or not np.allclose(np.abs(h).sum(1),1,atol=1e-4)):
                raise ValueError("Invalid normalized HRF")
            hrs.append(torch.tensor(h,dtype=torch.float32))
    return records,hrs


def atlas_spec(atlas,circuit_mode="anatomical"):
    if circuit_mode not in CIRCUIT_MODES:
        raise ValueError("Unknown circuit mode")
    if atlas == "public150" and circuit_mode=="anatomical":
        return rois150(), masks150()
    if atlas == "cbgtc_v1":
        from neurocircuit.atlas.cbgtc_v1 import canonical_rois, build_routing_mask, build_dynamics_mask
        rois=canonical_rois()
        masks=(build_routing_mask("core"),build_dynamics_mask("core"))
        if circuit_mode=="independent":
            masks=tuple(np.zeros_like(m,dtype=bool) for m in masks)
        return rois,masks
    raise ValueError(f"Unsupported atlas/circuit mode: {atlas}/{circuit_mode}")


def make_model(arch,seed,n_regions=150,circuit_mode="anatomical"):
    if circuit_mode not in CIRCUIT_MODES or (circuit_mode=="independent" and arch!="persistent"):
        raise ValueError("Independent control requires static persistent architecture")
    seed_all(seed)
    persistent=arch in ("persistent","gated")
    model=NeurocircuitMechDecomp(n_regions,n_cortical_regions=100,cortical_low_rank_rank=8,
        d_model=24,lag_interaction_dim=8,lag_embedding_mode="seconds",max_lag_seconds=6.,
        attention_mode="persistent_kernel" if persistent else "edge_conditioned_sparse",
        legacy_oldest_first=False,ssm_parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",include_systemic_observation=False,
        input_coupling="identity" if persistent else ("diagonal" if arch=="v4" else "low_rank"),
        temporal_kernel_size=5 if arch=="v4" else 1,
        modulator_triplets=candidates() if arch=="gated" else None)
    if circuit_mode=="independent":
        # Keep the same parameter shapes and initial RNG sequence. Both
        # cortical factors must be frozen at zero (the low-rank block bypasses
        # the sparse anatomical dynamics mask).
        with torch.no_grad():
            for factor in (model.ssm.cortical_U,model.ssm.cortical_V):
                factor.zero_();factor.requires_grad_(False)
    return model


@torch.no_grad()
def verify_circuit_mode(model,route,dyn,circuit_mode):
    if circuit_mode not in CIRCUIT_MODES:
        raise ValueError("Unknown circuit mode")
    if circuit_mode=="independent":
        if route.any() or dyn.any():
            raise ValueError("Independent control must have empty cross-region masks")
        A=model.ssm.continuous_matrices(dyn)[0]
        if torch.count_nonzero(A-torch.diag(A.diagonal())).item():
            raise ValueError("Independent control has nonzero cross-region dynamics")
        for factor in (model.ssm.cortical_U,model.ssm.cortical_V):
            if factor.requires_grad or torch.count_nonzero(factor).item():
                raise ValueError("Independent control requires frozen zero cortical factors")



@torch.no_grad()
def baseline_companion_radius(model,route,dyn,tr):
    """Spectral radius of zero-context persistent linearization.

    Does not certify global stability of a nonlinear time-varying gate.
    """
    Ad,Bd=model.dynamics_matrices(tr_seconds=tr,dynamics_mask=dyn)
    grid=torch.arange(int(np.floor(6/tr+1e-9))+1,device=Ad.device,dtype=Ad.dtype)*tr
    C=model.transformer.persistent.effective_kernel(route,grid)
    blocks=[Bd@C[:,:,k].T for k in range(C.shape[-1])]
    blocks[0]=blocks[0]+Ad
    n=Ad.shape[0]; l=len(blocks)
    companion=Ad.new_zeros((n*l,n*l))
    companion[:n]=torch.cat(blocks,dim=1)
    if l>1:companion[n:,:-n]=torch.eye(n*(l-1),device=Ad.device,dtype=Ad.dtype)
    return float(torch.linalg.eigvals(companion).abs().max())


@torch.no_grad()
def project_baseline_radius_(model,route,dyn,tr,limit):
    """Scale persistent coefficients conservatively to a tested feasible radius.

    Keeps the last verified feasible scale; no monotonicity of spectral radius
    is assumed for arbitrary signed A. The bound is at zero modulator context.
    """
    before=baseline_companion_radius(model,route,dyn,tr)
    if before<=limit:return before,1.
    coeff=model.transformer.persistent.coefficients
    original=coeff.clone()
    coeff.zero_()
    if baseline_companion_radius(model,route,dyn,tr)>limit:
        coeff.copy_(original)
        raise RuntimeError("A-only radius exceeds requested baseline limit")
    lo,hi=0.,1.
    for _ in range(10):
        mid=(lo+hi)*.5
        coeff.copy_(original*mid)
        if baseline_companion_radius(model,route,dyn,tr)<=limit:lo=mid
        else:hi=mid
    coeff.copy_(original*lo)
    after=baseline_companion_radius(model,route,dyn,tr)
    if after>limit+1e-5:
        coeff.zero_()
        after=baseline_companion_radius(model,route,dyn,tr)
        lo=0.
    return after,lo


def fit(paths,out,*,arch,mode="neural",steps=120,seed=0,split_seed=0,lr=1e-4,
        map_steps=50,refresh_visits=3,dynamics_weight=.02,estimator="alternating",
        forecast=True,gate_l1=0.,gate_lr=None,max_baseline_radius=None,radius_refresh=10, regularization=.1,
        atlas="public150",max_frames=0,preconditioner="diagonal",circuit_mode="anatomical"):
    if (arch not in ARCHS or mode not in ("bold","neural") or estimator not in ("alternating","coupled","ridge","joint_cg","joint_calibrated","joint_calibrated_em","joint_spectral")
        or min(steps,map_steps,refresh_visits)<1 or lr<=0 or dynamics_weight<0 or gate_l1<0
        or (gate_lr is not None and (gate_lr<=0 or arch!="gated"))
        or radius_refresh<1 or (max_baseline_radius is not None and
            (not 0<max_baseline_radius<1 or arch not in ("persistent","gated")))):
        raise ValueError("Invalid configuration")
    if estimator in ("coupled","joint_cg","joint_calibrated","joint_calibrated_em","joint_spectral") and arch not in ("persistent","gated"):
        raise ValueError("Coupled inference is restricted to persistent architectures here")
    if max_frames<0 or (atlas!="public150" and arch!="persistent"):
        raise ValueError("Non-public150 pilot supports persistent architecture only")
    validate_preconditioner(preconditioner,arch=arch,mode=mode,estimator=estimator)
    if circuit_mode=="independent" and (atlas!="cbgtc_v1" or arch!="persistent" or mode!="neural"):
        raise ValueError("Independent control requires static CBGTC neural mode")
    rois,masks=atlas_spec(atlas,circuit_mode); ids=[r.roi_id for r in rois]
    paths=list(map(Path,paths))
    records,hrs=load_records(paths,mode,ids)
    tr=records[0].tr_seconds
    if any(not np.isclose(r.tr_seconds,tr) for r in records):
        raise ValueError("Use single-TR cohort for this matched benchmark")
    splits=subject_split(records,seed=split_seed)
    burn=max(4,int(np.ceil(6/tr)))
    wins=[contiguous_window(r,max_frames,max(48,burn+10)) for r in records]
    raw=[torch.tensor(r.timeseries[:,w],dtype=torch.float32)[None] for r,w in zip(records,wins)]
    data=[_norm(z) for z in raw]
    route,dyn=map(torch.tensor,masks)
    striatum=[i for i,r in enumerate(rois) if r.group=="S"]
    targets=sorted({j for k,i,j in candidates()}) if atlas=="public150" else striatum
    train=[i for i,s in enumerate(splits) if s=="train"]
    model=make_model(arch,seed,len(ids),circuit_mode)
    model.initialize_routing_(route)
    verify_circuit_mode(model,route,dyn,circuit_mode)
    gate=model.transformer.persistent.modulation if arch=="gated" else None
    if gate_lr is None:
        optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    else:
        optimizer=torch.optim.Adam([{"params":[p for p in model.parameters() if p is not gate.beta]},
                                    {"params":[gate.beta],"lr":gate_lr}],lr=lr)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    kwargs=dict(tr_seconds=tr,dynamics_mask=dyn,max_lag_seconds=6.)
    # Train-only diagonal BOLD comparator; no train AR parameters use held-out participants.
    numerator=sum((data[i][...,:-1]*data[i][...,1:]).sum((0,2)) for i in train)
    denominator=sum(data[i][...,:-1].square().sum((0,2)) for i in train)
    ar=numerator/denominator.clamp_min(1e-8)
    independent_cache={}
    solver_history=[]
    calibrated=estimator in ("joint_calibrated","joint_calibrated_em","joint_spectral")
    if calibrated:
        if mode!="neural":raise ValueError("noise calibration requires fixed-HRF neural mode")
        if len({data[i].shape[-1] for i in train})!=1:
            raise ValueError("spectral pilot needs matched training scan lengths")
        cal=calibrate_spectra(_np(torch.cat([data[i] for i in train])),
                          _np(torch.stack([hrs[i] for i in train])))
        q0,r0=bounded_variances(torch.tensor(cal.process_var,dtype=torch.float32),
            torch.tensor(cal.observation_var,dtype=torch.float32),torch.tensor(cal.observed_var,dtype=torch.float32))
        noise_q,noise_r=q0.clone(),r0.clone()
        scale=torch.tensor(cal.observed_var,dtype=torch.float32)
    noise_history=[];noise_moments={}
    def infer(i,z=None,*,samples=False):
        full=z is None
        if full and estimator=="ridge" and i in independent_cache:return independent_cache[i]
        z=data[i] if full else z
        if mode=="bold":return z,None
        model.eval()
        ek=dict(**kwargs,hrf_kernel=hrs[i],dynamics_weight=dynamics_weight)
        if estimator=="ridge":
            est=infer_ridge(model,z,route,regularization=regularization,**ek)
        elif calibrated:
            est=solve_cg(infer_joint_cg,model,z,route,n_steps=2*map_steps,regularization=regularization,
                preconditioner=preconditioner,context=f"group run index {i}",
                observation_var=noise_r,process_var=noise_q,posterior_draws=2 if samples else 0,
                antithetic=True,**ek)
            solver_history.extend(est["history"]+est.get("posterior_history",[]))
        elif estimator=="joint_cg":
            est=solve_cg(infer_joint_cg,model,z,route,n_steps=2*map_steps,regularization=regularization,
                preconditioner=preconditioner,context=f"group run index {i}",**ek)
            solver_history.extend(est["history"])
        elif estimator=="coupled":
            est=infer_latent_states_coupled(model,z,route,n_steps=2*map_steps,**ek)
        else:
            est=infer_latent_and_drive_alternating(model,z,route,n_outer_steps=2,
                    map_steps_first=map_steps,map_steps_refine=map_steps,**ek)
        answer=est["x_hat"].detach(),est
        if full and estimator=="ridge":independent_cache[i]=answer
        return answer
    def loss(x,details=False):
        return latent_dynamics_loss(model,x,route,**kwargs,burn_in=burn,return_details=details)
    order=[];rng=np.random.default_rng(seed)
    while len(order)<steps:order+=rng.permutation(train).tolist()
    cache={};visits={i:0 for i in train};history=[];radius_history=[]
    for step,i in enumerate(order[:steps]):
        if i not in cache or visits[i]%refresh_visits==0:
            xx,est=infer(i,samples=calibrated)
            if calibrated:
                cache[i]=est["posterior_samples"].flatten(0,1)
                if estimator!="joint_spectral":
                    noise_moments[i]=posterior_moments(model,xx,est["posterior_samples"],data[i],
                        route,tr_seconds=tr,hrf_kernel=hrs[i],dynamics_mask=dyn,burn=max(burn,hrs[i].shape[-1]-1))
                    if len(noise_moments)==len(train):
                        qe,re=map(torch.stack,zip(*noise_moments.values()))
                        qe,re=bounded_variances(qe.mean(0),re.mean(0),scale)
                        noise_q.copy_((noise_q*qe).sqrt())
                        if estimator=="joint_calibrated_em":noise_r.copy_((noise_r*re).sqrt())
                        noise_history.append(dict(step=step+1,process_var=_np(noise_q).tolist(),observation_var=_np(noise_r).tolist()))
                        noise_moments.clear()
            else:cache[i]=xx
        visits[i]+=1
        model.train()
        optimizer.zero_grad()
        if calibrated:
            _,det=loss(cache[i],True)
            weight=1/noise_q
            v=(det["residual"][...,burn:].square()*weight[None,:,None]).mean()/weight.mean()
        else:v=loss(cache[i])
        if gate is not None and gate_l1:
            v=v+gate_l1*gate.beta.abs().sum()
        if not torch.isfinite(v):raise RuntimeError("Nonfinite training objective")
        v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();model.project_routing_()
        if max_baseline_radius is not None and ((step+1)%radius_refresh==0 or step==steps-1):
            radius,radius_scale=project_baseline_radius_(model,route,dyn,tr,max_baseline_radius)
            radius_history.append(dict(step=step+1,radius=radius,scale=radius_scale))
        history.append(float(v.detach()))
        if step==0 or (step+1)%20==0 or step==steps-1:
            print(arch,mode,step+1,steps,history[-1],flush=True)
    model.eval()
    verify_circuit_mode(model,route,dyn,circuit_mode)
    rows=[]; gate_rows=[]
    stable=None
    with torch.no_grad():
        Ac,Bc=model.ssm.continuous_matrices(dyn)
        Ad,Bd=model.dynamics_matrices(tr_seconds=tr,dynamics_mask=dyn)
        # Evaluate the actual baseline companion matrix; A stability alone is insufficient.
        if arch in ("persistent","gated"):
            stable=baseline_companion_radius(model,route,dyn,tr)
    for i,(r,split) in enumerate(zip(records,splits)):
        x,est=infer(i)
        with torch.no_grad():
            _,d=loss(x,True)
            pred=d["prediction"][...,burn:]; target=x[...,burn+1:]; p=x[...,burn:-1]
            m=dict(split=split,subject=r.subject_id,run=r.run_id,tr=tr,
                   architecture=arch,mode=mode,steps=steps,
                   dynamics_mse=_mse(pred,target),
                   striatum_dynamics_mse=_mse(pred[:,striatum],target[:,striatum]),
                   gated_target_dynamics_mse=_mse(pred[:,targets],target[:,targets]),
                   state_persistence_mse=_mse(p,target),
                   state_acf=float(torch.mean(torch.sum(p*target,-1)/
                              (torch.sum(p.square(),-1)*torch.sum(target.square(),-1)).sqrt().clamp_min(1e-10))))
            if mode=="bold":
                m["bold_ar_mse"]=_mse(p*ar[None,:,None],target)
                m["striatum_bold_ar_mse"]=_mse((p*ar[None,:,None])[:,striatum],target[:,striatum])
            else:
                m["bold_reconstruction_mse"]=float(est["observation"]["residual"].square().mean())
                m["striatum_bold_reconstruction_mse"]=float(est["observation"]["residual"][:,striatum].square().mean())
            rr=d["route"]
            if gate is not None:
                betas=gate.beta.clone()
                gate.beta.zero_()
                _,ab=loss(x,True)
                gate.beta.copy_(betas)
                m["gated_target_zero_beta_mse"]=_mse(ab["prediction"][:,targets,burn:],target[:,targets])
                for q,(k,s,t) in enumerate(candidates()):
                    gate_rows.append(dict(subject=r.subject_id,split=split,modulator=ids[k],source=ids[s],
                        target=ids[t],beta=float(betas[q])))
            # Save comparable ROI-indexed mechanistic outputs. Effective kernel is baseline mass,
            # not unobserved true synaptic efficacy, and can coexist with signed A dynamics.
            arrays={k:_np(rr[k][0]) for k in ("edge_mass","edge_drive_mean","edge_drive_rms",
                          "edge_lag_centroid_seconds","edge_lag_peak_seconds","edge_lag_concentration")}
            if "effective_kernel" in rr:arrays["effective_kernel"]=_np(rr["effective_kernel"])
            if gate is not None:
                arrays.update(edge_gate=_np(rr["edge_gate"][0]),modulator_triplets=_np(gate.triplets),beta=_np(gate.beta))
            np.savez_compressed(out/f"run-{i:05d}.npz",x_hat=_np(x[0]),roi_ids=ids,
                  target_indices=targets, A_c=_np(Ac),B_c=_np(Bc),tr=tr,**arrays)
        # Conditional prefix forecast with prefix-only normalization. Precalibrated
        # full-run HRF/vascular processing remains a limitation.
        if forecast and split!="train":
            scores=[]
            for anchor in sorted({raw[i].shape[-1]//2,raw[i].shape[-1]*3//4,raw[i].shape[-1]-12}):
                if anchor<=burn or anchor+6>raw[i].shape[-1]:continue
                z=_norm(raw[i],anchor)
                xp,_=infer(i,z[...,:anchor])
                with torch.no_grad():
                    xf=model.rollout(xp,route,steps=6,**kwargs)
                    yhat=(xf if mode=="bold" else model.observe_latent(torch.cat((xp,xf),-1),
                         hrf_kernel=hrs[i],tr_seconds=tr)["y_hat"][...,-6:])
                    y=z[...,anchor:anchor+6]
                    prev=z[...,anchor-1:anchor]
                    arpred=prev*ar[None,:,None]**torch.arange(1,7)[None,None,:]
                    scores.append([_mse(yhat,y),_mse(prev.expand_as(y),y),_mse(arpred,y),
                        _mse(yhat[:,striatum],y[:,striatum]),_mse(arpred[:,striatum],y[:,striatum]),
                        _mse(yhat[:,targets],y[:,targets]),_mse(arpred[:,targets],y[:,targets])])
            if scores:
                for k,v in zip(("prefix6_mse","prefix6_persistence_mse","prefix6_ar_mse",
                                "prefix6_striatum_mse","prefix6_striatum_ar_mse",
                                "prefix6_targets_mse","prefix6_targets_ar_mse"),np.mean(scores,axis=0)):
                    m[k]=float(v)
        rows.append(m);_write_csv(out/"metrics.csv",rows)
    _write_csv(out/"gates.csv",gate_rows)
    cfg=dict(atlas=atlas,max_frames=max_frames,architecture=arch,mode=mode,circuit_mode=circuit_mode,steps=steps,seed=seed,split_seed=split_seed,lr=lr,
             map_steps=map_steps,refresh_visits=refresh_visits,dynamics_weight=dynamics_weight,
             estimator=estimator,regularization=regularization,preconditioner=preconditioner,solver_history=solver_history,gate_l1=gate_l1,gate_lr=gate_lr,forecast=forecast,baseline_companion_radius=stable,
             radius_limit=max_baseline_radius,radius_history=radius_history,
             paths=[str(p) for p in paths],splits=splits,roi_ids=ids,training_loss=history)
    if calibrated:
        cfg.update(noise_calibration=dict(initial_process_var=_np(q0).tolist(),initial_observation_var=_np(r0).tolist(),
            process_var=_np(noise_q).tolist(),observation_var=_np(noise_r).tolist(),spectral_rho=cal.rho.tolist(),
            spectral_grid_boundary=cal.at_grid_boundary.tolist(),history=noise_history,
            spectral_objective=cal.objective.tolist()))
    (out/"config.json").write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")
    torch.save(dict(config=cfg,model_state_dict=model.state_dict(),routing_mask=_np(route),
                    dynamics_mask=_np(dyn)),out/"model.pt")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",required=True);p.add_argument("--out-dir",required=True)
    p.add_argument("--architecture",choices=ARCHS,required=True)
    p.add_argument("--atlas",choices=("public150","cbgtc_v1"),default="public150")
    p.add_argument("--max-frames",type=int,default=0)
    p.add_argument("--mode",choices=("bold","neural"),default="neural")
    p.add_argument("--steps",type=int,default=120);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--split-seed",type=int,default=0)
    p.add_argument("--lr",type=float,default=1e-4);p.add_argument("--map-steps",type=int,default=50)
    p.add_argument("--refresh-visits",type=int,default=3);p.add_argument("--dynamics-weight",type=float,default=.02)
    p.add_argument("--gate-l1",type=float,default=0.)
    p.add_argument("--gate-lr",type=float,help="Optional separate learning rate for unitless gate coefficients")
    p.add_argument("--max-baseline-radius",type=float,help="Experimental periodic zero-context spectral radius projection")
    p.add_argument("--radius-refresh",type=int,default=10)
    p.add_argument("--estimator",choices=("alternating","coupled","ridge","joint_cg","joint_calibrated","joint_calibrated_em","joint_spectral"),default="alternating")
    p.add_argument("--regularization",type=float,default=.1)
    p.add_argument("--preconditioner",choices=CG_PRECONDITIONERS,default="diagonal")
    p.add_argument("--circuit-mode",choices=CIRCUIT_MODES,default="anatomical")
    p.add_argument("--no-forecast",action="store_true")
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args();torch.set_num_threads(a.threads)
    fit(sorted(Path(a.runs).glob("*.npz")),a.out_dir,arch=a.architecture,mode=a.mode,
        steps=a.steps,seed=a.seed,split_seed=a.split_seed,lr=a.lr,map_steps=a.map_steps,
        refresh_visits=a.refresh_visits,dynamics_weight=a.dynamics_weight,
        estimator=a.estimator,forecast=not a.no_forecast,gate_l1=a.gate_l1,gate_lr=a.gate_lr,
        max_baseline_radius=a.max_baseline_radius,radius_refresh=a.radius_refresh,regularization=a.regularization,atlas=a.atlas,max_frames=a.max_frames,preconditioner=a.preconditioner,circuit_mode=a.circuit_mode)

if __name__=="__main__":main()
