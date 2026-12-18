"""Joint mechanism recovery with active third-region gating and BOLD observations.

Known mode receives exact simulated hemodynamic inputs, not neural states.
Misspecified mode receives biased hemodynamic inputs. Oracle sees neural
states and is only a recovery ceiling. All metrics involving true states
are synthetic diagnostics, not achievable clinical-data scores.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from neurocircuit.inference.alternating import infer_latent_and_drive_alternating
from neurocircuit.inference.coupled_map import infer_latent_states_coupled
from neurocircuit.inference.regularized_hrf import infer_ridge, infer_joint_cg
from neurocircuit.inference.noise_calibration import calibrate_spectra,bounded_variances,posterior_moments
from neurocircuit.models.observation_model import delayed_systemic_component
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.synthetic.gated_world import N, SCENARIOS, TRIPLET, generate_gated
from neurocircuit.training.losses import latent_dynamics_loss
from neurocircuit.utils.seed import seed_all


def _np(x):
    return x.detach().cpu().numpy()


def _rmse(x,y):
    return float(np.sqrt(np.mean((x-y)**2)))


def _corr(x,y):
    a=x-x.mean(-1,keepdims=True)
    b=y-y.mean(-1,keepdims=True)
    den=np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
    corr=np.divide((a*b).sum(-1),den,out=np.zeros_like(den),where=den>1e-12)
    return float(corr.mean())


def _gate(beta,x):
    return np.exp(1.5*np.tanh(beta*np.tanh(x[:,3])/1.5))


def _acf(x):
    return _corr(x[...,1:],x[...,:-1])


def fit_condition(w, *, seed=0, architecture="gated", mode="known",
                  estimator="coupled", steps=300, refresh=20, map_steps=100,
                  lr=.005, dynamics_weight=.02, n_train=4, triplet_set="nominated", regularization=.1):
    if (architecture not in ("gated","static") or mode not in ("oracle","known","misspecified","regional_misspecified")
            or estimator not in ("coupled","alternating","ridge","joint_cg","joint_posterior","joint_adaptive","joint_calibrated","joint_calibrated_em","joint_calibrated_warm","joint_spectral") or min(steps,refresh,map_steps)<1
            or not 1<=n_train<len(w.x) or lr<=0 or dynamics_weight<0
            or triplet_set not in ("nominated","competing")):
        raise ValueError("invalid benchmark configuration")
    seed_all(seed)
    triplets=[TRIPLET] if triplet_set=="nominated" else [TRIPLET,(1,0,2),(3,1,2)]
    model=NeurocircuitMechDecomp(N,attention_mode="persistent_kernel",
        lag_embedding_mode="seconds",max_lag_seconds=6.,
        ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
        input_coupling="identity",include_systemic_observation=True,
        modulator_triplets=triplets if architecture=="gated" else None)
    f=lambda a:torch.as_tensor(a,dtype=torch.float32)
    rt,dm=torch.tensor(w.route),torch.tensor(w.dynamics)
    model.initialize_routing_(rt)
    truth,y=f(w.x),f(w.y)
    h,delay,amp=w.hrf.copy(),w.delay.copy(),w.amplitude.copy()
    if mode in ("misspecified","regional_misspecified"):
        if mode=="misspecified":
            h=np.pad(h[:,:-1],((0,0),(1,0)))
        else:
            # Opposite errors in local HRF latency for receiver and modulator.
            h[2]=np.r_[0.,h[2,:-1]]
            h[3]=np.r_[h[3,1:],0.]
        h/=h.sum(1,keepdims=True)
        delay+=np.linspace(-1.,1.,N)
        amp*=.8
    th,td,ta,ts=map(f,(h,delay,amp,w.systemic))

    independent_cache={}
    solver_history=[]
    # Approximate EM: conditional draws account for state variance; estimate
    # diagonal process variances from training data, never oracle innovations.
    # Known observation noise is privileged in this synthetic diagnostic.
    adaptive=estimator=="joint_adaptive" and mode!="oracle"
    if adaptive and w.observation_sd<=0:raise ValueError("adaptive mode requires positive known observation noise")
    process_var=torch.full((N,),w.observation_sd**2/max(dynamics_weight,1e-5)) if adaptive else None
    noise_weight=lambda: (w.observation_sd**2/process_var).clamp(1e-4,10.)
    calibrated=estimator in ("joint_calibrated","joint_calibrated_em","joint_calibrated_warm","joint_spectral") and mode!="oracle"
    if calibrated:
        clean=y[:n_train]-delayed_systemic_component(ts[:n_train],td,ta,w.tr)
        cal=calibrate_spectra(_np(clean),h)
        q0,r0=bounded_variances(f(cal.process_var),f(cal.observation_var),f(cal.observed_var))
        process_var=q0.clone()
        observation_var=r0.clone()
        noise_scale=f(cal.observed_var)
    noise_history=[]
    last_est=None
    warming=False
    def infer(sel,*,samples=False,draw_count=None):
        nonlocal last_est
        if mode=="oracle":
            return truth[sel].detach()
        key=(sel.start,sel.stop)
        if estimator=="ridge" and key in independent_cache:return independent_cache[key]
        model.eval()
        kwargs=dict(tr_seconds=w.tr,hrf_kernel=th,systemic_waveform=ts[sel],
                    vascular_delay_seconds=td,vascular_amplitude=ta,
                    dynamics_mask=dm,dynamics_weight=noise_weight() if adaptive else dynamics_weight,max_lag_seconds=6.)
        if estimator=="ridge":
            est=infer_ridge(model,y[sel],rt,regularization=regularization,**kwargs)
        elif calibrated and warming:
            est=infer_joint_cg(model,y[sel],rt,n_steps=2*map_steps,regularization=regularization,**kwargs)
            solver_history.extend(est["history"])
        elif calibrated:
            est=infer_joint_cg(model,y[sel],rt,n_steps=2*map_steps,regularization=regularization,
                posterior_draws=(draw_count if draw_count is not None else 2) if samples else 0,
                antithetic=True,observation_var=observation_var,process_var=process_var,**kwargs)
            solver_history.extend(est["history"]+est.get("posterior_history",[]))
        elif estimator in ("joint_cg","joint_posterior","joint_adaptive"):
            est=infer_joint_cg(model,y[sel],rt,n_steps=2*map_steps,regularization=regularization,
                posterior_draws=2 if samples and estimator in ("joint_posterior","joint_adaptive","joint_calibrated","joint_calibrated_em","joint_calibrated_warm","joint_spectral") else 0,
                observation_sd=w.observation_sd,**kwargs)
            solver_history.extend(est["history"]+est.get("posterior_history",[]))
        elif estimator=="coupled":
            est=infer_latent_states_coupled(model,y[sel],rt,n_steps=2*map_steps,**kwargs)
        else:
            est=infer_latent_and_drive_alternating(model,y[sel],rt,n_outer_steps=2,
                         map_steps_first=map_steps,map_steps_refine=map_steps,**kwargs)
        last_est=est
        if samples and "posterior_samples" in est:
            return est["posterior_samples"].flatten(0,1).detach()
        x=est["x_hat"].detach()
        if estimator=="ridge":independent_cache[key]=x
        return x

    burn=max(len(w.lag_seconds)-1,w.hrf.shape[1]-1)
    if burn>=w.x.shape[-1]-2:
        raise ValueError("insufficient time points for common HRF burn-in")
    train,test=slice(0,n_train),slice(n_train,None)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    losses=[]
    warm_steps=(int(.4*steps)//refresh)*refresh if estimator=="joint_calibrated_warm" else 0
    for step in range(steps):
        warming=step<warm_steps
        if step%refresh==0:
            xfit=infer(train,samples=True)
            if adaptive:
                with torch.no_grad():
                    _,dd=latent_dynamics_loss(model,xfit,rt,tr_seconds=w.tr,
                        dynamics_mask=dm,burn_in=burn,return_details=True)
                    v=dd["residual"][...,burn:].square().mean((0,2)).clamp(1e-4,4.)
                    process_var.copy_((process_var*v).sqrt())
            if calibrated and not warming and estimator!="joint_spectral":
                with torch.no_grad():
                    q,r=posterior_moments(model,last_est["x_hat"],last_est["posterior_samples"],
                        y[train],rt,tr_seconds=w.tr,hrf_kernel=th,dynamics_mask=dm,burn=burn,
                        systemic_waveform=ts[train],vascular_delay_seconds=td,vascular_amplitude=ta)
                    q,r=bounded_variances(q,r,noise_scale)
                    process_var.copy_((process_var*q).sqrt())
                    if estimator=="joint_calibrated_em":
                        observation_var.copy_((observation_var*r).sqrt())
                    noise_history.append(torch.stack((process_var,observation_var)).clone())
        model.train()
        opt.zero_grad()
        if adaptive or (calibrated and not warming):
            _,dd=latent_dynamics_loss(model,xfit,rt,tr_seconds=w.tr,
                        dynamics_mask=dm,burn_in=burn,return_details=True)
            weight=(1/process_var) if calibrated else noise_weight()
            loss=(dd["residual"][...,burn:].square()*weight[None,:,None]).mean()/weight.mean()
        else:
            loss=latent_dynamics_loss(model,xfit,rt,tr_seconds=w.tr,
                        dynamics_mask=dm,burn_in=burn)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        model.project_routing_()
        if step==0 or (step+1)%refresh==0 or step==steps-1:
            losses.append(float(loss.detach()))
    warming=False
    if calibrated:
        # Conditional predictive-state uncertainty on held-out synthetic runs.
        infer(test,samples=True,draw_count=12)
        xhat=last_est["x_hat"]
        posterior_sd=last_est["posterior_samples"].std(0,unbiased=False)
        stop=w.x.shape[-1]-burn if w.x.shape[-1]-2*burn>=16 else w.x.shape[-1]
        posterior_coverage=float(((truth[test]-xhat).abs()<=1.645*posterior_sd)[...,burn:stop].float().mean())
        posterior_sd_mean=float(posterior_sd[...,burn:stop].mean())
    else:
        xhat=infer(test)
        posterior_coverage=None;posterior_sd_mean=None
    xtrain=infer(train,samples=True)
    model.eval()
    with torch.no_grad():
        a=_np(model.ssm.effective_A_continuous(dm))
        out=model.route_latent(xhat,rt,tr_seconds=w.tr)
        c=_np(out["effective_kernel"])
        betas=(_np(model.transformer.persistent.modulation.beta) if architecture=="gated"
               else np.zeros(len(triplets)))
        beta=float(betas[0])
        if architecture=="gated":
            edge_idx=model.transformer.persistent.modulation.edges.tolist().index([0,2])
            actual_gates=_np(out["edge_gate"][:,edge_idx])
            truth_gates=_np(model.route_latent(truth[test],rt,tr_seconds=w.tr)["edge_gate"][:,edge_idx])
        else:
            actual_gates=truth_gates=np.ones((len(xhat),w.x.shape[-1]))
        yhat=_np(model.observe_latent(xhat,hrf_kernel=th,tr_seconds=w.tr,
                    systemic_waveform=ts[test],vascular_delay_seconds=td,
                    vascular_amplitude=ta)["y_hat"])
        _,detail=latent_dynamics_loss(model,truth[test],rt,tr_seconds=w.tr,
                     dynamics_mask=dm,burn_in=burn,return_details=True)
        _,train_detail=latent_dynamics_loss(model,xtrain,rt,tr_seconds=w.tr,
                     dynamics_mask=dm,burn_in=burn,return_details=True)
        innovation_sd_hat=(_np(process_var.sqrt()) if calibrated else
            _np(train_detail["residual"][...,burn:].square().mean((0,2)).sqrt()))/np.sqrt(w.tr)
        true_r=np.full(N,w.observation_sd) if w.measurement_sd is None else w.measurement_sd
        observation_sd_hat=(_np(observation_var.sqrt()) if calibrated else
                            (true_r if mode=="oracle" else np.full(N,w.observation_sd)))
        _,inferred=latent_dynamics_loss(model,xhat,rt,tr_seconds=w.tr,
                     dynamics_mask=dm,burn_in=burn,return_details=True)
    xt,xh=w.x[test],_np(xhat)
    sl=slice(burn,None)
    gtrue,ghat=_gate(w.beta,xt)[...,sl],actual_gates[...,sl]
    g_on_truth=truth_gates[...,sl]
    ct=w.C.sum(-1); ch=c.sum(-1)
    amask=w.dynamics.T|np.eye(N,dtype=bool)
    row=dict(seed=seed,scenario=w.scenario,architecture=architecture,mode=mode,
             estimator=estimator if mode!="oracle" else "oracle",triplet_set=triplet_set,steps=steps,tr=w.tr,
             observation_sd=w.observation_sd,train_runs=n_train,test_runs=len(xt),burn=burn,
             process_sd_rmse=_rmse(innovation_sd_hat,w.innovation_sd),
             observation_sd_rmse=_rmse(observation_sd_hat,true_r),
             posterior_conditional_90_coverage=posterior_coverage,posterior_sd_mean=posterior_sd_mean,
             final_loss=losses[-1],
             true_history_target_mse=float(detail["residual"][:,2,burn:].square().mean()),
             inferred_target_mse=float(inferred["residual"][:,2,burn:].square().mean()),
             latent_r=_corr(xh[...,sl],xt[...,sl]),
             source_r=_corr(xh[:,0,sl],xt[:,0,sl]),
             modulator_r=_corr(xh[:,3,sl],xt[:,3,sl]),
             receiver_r=_corr(xh[:,2,sl],xt[:,2,sl]),
             bold_reconstruction_mse=_rmse(yhat[...,sl],w.y[test][...,sl])**2,
             gate_trajectory_rmse=_rmse(ghat,gtrue),
             gate_on_true_history_rmse=_rmse(g_on_truth,gtrue),
             gate_trajectory_r=_corr(ghat,gtrue) if w.beta!=0 and np.std(ghat)>1e-12 else None,
             gate_sd_true=float(gtrue.std()),gate_sd_hat=float(ghat.std()),
             decoy_beta_absmax=float(np.abs(betas[1:]).max()) if len(betas)>1 else None,
             A_rmse=_rmse(a[amask],w.A[amask]),
             kernel_rmse=_rmse(c[w.route],w.C[w.route]),
             edge_rmse=_rmse(ch[w.route],ct[w.route]),
             beta_true=w.beta,beta_hat=beta,
             pathway_true=float(ct[0,2]),pathway_hat=float(ch[0,2]),
             other_true=float(ct[1,2]),other_hat=float(ch[1,2]),
             additive_true=float(ct[3,2]),additive_hat=float(ch[3,2]),
             target_input_true=float(ct[:,2].sum()),target_input_hat=float(ch[:,2].sum()),
             lag_true=float(np.dot(w.C[0,2],w.lag_seconds)/ct[0,2]),
             lag_hat=float(np.dot(c[0,2],w.lag_seconds)/max(ch[0,2],1e-12)),
             recurrent_true=float(w.A[4,2]),recurrent_hat=float(a[4,2]),
             source_rms_true=float(np.sqrt(np.mean(xt[:,0,sl]**2))),
             source_rms_hat=float(np.sqrt(np.mean(xh[:,0,sl]**2))),
             source_acf_true=_acf(xt[:,0,sl]),source_acf_hat=_acf(xh[:,0,sl]),
             source_decay_true=float(w.A[0,0]),source_decay_hat=float(a[0,0]),
             modulator_rms_true=float(np.sqrt(np.mean(xt[:,3,sl]**2))),
             modulator_rms_hat=float(np.sqrt(np.mean(xh[:,3,sl]**2))))
    if any(isinstance(v,float) and not np.isfinite(v) for v in row.values()):
        raise RuntimeError("nonfinite metric")
    arrays=dict(A_true=w.A,A_hat=a,C_true=w.C,C_hat=c,lag_seconds=w.lag_seconds,
        x_true=xt,x_hat=xh,y_true=w.y[test],y_hat=yhat,gate_true=gtrue,gate_hat=ghat,
        gate_hat_on_true_history=g_on_truth,hrf_true=w.hrf,hrf_supplied=h,
        delay_true=w.delay,delay_supplied=delay,amplitude_true=w.amplitude,amplitude_supplied=amp,
        loss_history=np.array(losses),triplets=np.array(triplets),betas_hat=betas,
        innovation_sd_hat=innovation_sd_hat,innovation_sd_true=w.innovation_sd,
        observation_sd_hat=observation_sd_hat,observation_sd_true=true_r,
        noise_history=np.array([_np(v) for v in noise_history]),
        initial_process_var=_np(q0) if calibrated else np.full(N,np.nan),
        initial_observation_var=_np(r0) if calibrated else np.full(N,np.nan),
        solver_relative_residual=np.array([v["relative_residual"] for v in solver_history]))
    return row,arrays


CONTRASTS=("beta","pathway","other","additive","target_input","lag","recurrent","source_rms","source_decay","modulator_rms","gate_sd")


def paired_changes(rows):
    keys=("seed","architecture","mode","estimator","triplet_set")
    identity=lambda r:tuple(r[k] for k in keys)
    baseline={identity(r):r for r in rows if r["scenario"]=="baseline"}
    out=[]
    for r in rows:
        if r["scenario"]=="baseline" or identity(r) not in baseline:
            continue
        base=baseline[identity(r)]
        for m in CONTRASTS:
            t=r[m+"_true"]-base[m+"_true"]
            h=r[m+"_hat"]-base[m+"_hat"]
            out.append(dict(**{k:r[k] for k in keys},scenario=r["scenario"],metric=m,
                            true_change=t,estimated_change=h,error=h-t))
    return out


def _write_csv(path,rows):
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--refresh",type=int,default=20)
    p.add_argument("--map-steps",type=int,default=100)
    p.add_argument("--lr",type=float,default=.005)
    p.add_argument("--dynamics-weight",type=float,default=.02)
    p.add_argument("--tr",type=float,default=1.)
    p.add_argument("--runs",type=int,default=6)
    p.add_argument("--train-runs",type=int,default=4)
    p.add_argument("--frames",type=int,default=192)
    p.add_argument("--observation-sd",type=float,default=.03)
    p.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=["baseline","gating","source","modulator","pathway","receiver","lag","additive","recurrent","vascular","no_gate","null","scale_alias"])
    p.add_argument("--architectures",nargs="+",choices=("gated","static"),default=["gated"])
    p.add_argument("--modes",nargs="+",choices=("oracle","known","misspecified","regional_misspecified"),default=["known"])
    p.add_argument("--estimators",nargs="+",choices=("coupled","alternating","ridge","joint_cg","joint_posterior","joint_adaptive","joint_calibrated","joint_calibrated_em","joint_calibrated_warm","joint_spectral"),default=["coupled","alternating"])
    p.add_argument("--regularization",type=float,default=.1)
    p.add_argument("--triplet-set",choices=("nominated","competing"),default="nominated")
    p.add_argument("--threads",type=int,default=1)
    args=p.parse_args()
    if min(args.steps,args.refresh,args.seeds,args.map_steps,args.threads)<1 or not 1<=args.train_runs<args.runs:
        p.error("invalid counts")
    torch.set_num_threads(args.threads)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_text(json.dumps(vars(args),indent=2)+"\n")
    rows=[]
    for seed in range(args.seed,args.seed+args.seeds):
        for scenario in dict.fromkeys(["baseline",*args.scenarios]):
            world=generate_gated(scenario,seed=seed,runs=args.runs,frames=args.frames,
                                  tr=args.tr,observation_sd=args.observation_sd)
            for mode in args.modes:
                for estimator in (args.estimators if mode!="oracle" else ["coupled"]):
                    for arch in args.architectures:
                        print(seed,scenario,mode,estimator,arch,flush=True)
                        row,arr=fit_condition(world,seed=seed,architecture=arch,mode=mode,
                              estimator=estimator,steps=args.steps,refresh=args.refresh,
                              map_steps=args.map_steps,lr=args.lr,dynamics_weight=args.dynamics_weight,
                              n_train=args.train_runs,triplet_set=args.triplet_set,regularization=args.regularization)
                        print("  beta %.3f (true %.3f), target MSE %.5f, latent r %.3f" % (
                               row["beta_hat"],row["beta_true"],row["true_history_target_mse"],row["latent_r"]),flush=True)
                        rows.append(row)
                        stem="_".join(str(row[k]) for k in ("seed","scenario","mode","estimator","architecture"))
                        np.savez_compressed(out/(stem+".npz"),**arr)
                        _write_csv(out/"metrics.csv",rows)
                        _write_csv(out/"paired_changes.csv",paired_changes(rows))


if __name__=="__main__":
    main()
