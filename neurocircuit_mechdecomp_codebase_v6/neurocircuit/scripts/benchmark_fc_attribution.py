"""Between-profile synthetic FC attribution, not biological identification.

Fit two subjects separately on raw-scale BOLD (or oracle neural states).
Use supplied simulated hemodynamics. Legacy estimators receive nominal
observation noise; calibrated estimators estimate both diagonal noise
variances from training BOLD, without actual noise SDs or neural truth.
Compare exact six-block Shapley on independently simulated FC for the
fitted vs true profiles. No matching of the observed FC is imposed.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from neurocircuit.synthetic.gated_world import generate_gated,SCENARIOS
from neurocircuit.synthetic.fc_attribution import profile,attribute,fc,BLOCKS
from neurocircuit.scripts.benchmark_gated_hemodynamics import fit_condition


def run(out,*,estimator="ridge",seed=0,steps=500,refresh=25,map_steps=100,
        regularization=.1,dynamics_weight=.02,scenarios=("baseline","source","pathway","receiver","lag","gating","vascular","null"),
        replicate_runs=8,replicate_frames=768,train_runs=4,frames=192,
        hemodynamics="known",independent_subjects=False,heterogeneous_observation=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    if "baseline" not in scenarios:raise ValueError("baseline required")
    worlds={s:generate_gated(s,seed=seed+(137*i if independent_subjects else 0),
                             runs=train_runs+2,frames=frames,heterogeneous_observation=heterogeneous_observation) for i,s in enumerate(scenarios)}
    fits={};metrics=[];rows=[]
    def write(name,rs):
        if rs:
            fields=list(dict.fromkeys(k for r in rs for k in r))
            with (out/name).open("w",newline="") as f:
                wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rs)
    (out/"config.json").write_text(json.dumps(dict(estimator=estimator,seed=seed,steps=steps,
        refresh=refresh,map_steps=map_steps,regularization=regularization,dynamics_weight=dynamics_weight,
        scenarios=scenarios,replicate_runs=replicate_runs,replicate_frames=replicate_frames,
        train_runs=train_runs,frames=frames,hemodynamics=hemodynamics,
        independent_subjects=independent_subjects,heterogeneous_observation=heterogeneous_observation),indent=2))
    for s,w in worlds.items():
        row,arr=fit_condition(w,seed=seed,mode="oracle" if estimator=="oracle" else hemodynamics,
            estimator="ridge" if estimator=="oracle" else estimator,steps=steps,refresh=refresh,
            map_steps=map_steps,n_train=train_runs,regularization=regularization,dynamics_weight=dynamics_weight)
        metrics.append(row)
        fits[s]=arr
        np.savez_compressed(out/f"{s}.npz",**arr)
        write("metrics.csv",metrics)
        print(estimator,s,"latent_r",round(row["latent_r"],3),"kernel_rmse",round(row["kernel_rmse"],4),flush=True)
        if s=="baseline":continue
        w0=worlds["baseline"];f0=fits["baseline"]
        args=dict(tr=w.tr,seed=seed+10000,runs=replicate_runs,frames=replicate_frames)
        truth=attribute(profile(w0),profile(w),**args)
        obs=float(fc(w.y[train_runs:],burn=w.hrf.shape[-1]-1)-fc(w0.y[train_runs:],burn=w0.hrf.shape[-1]-1))
        shared=dict(seed=seed,estimator=estimator,scenario=s,hemodynamics=hemodynamics,
                    independent_subjects=independent_subjects,heterogeneous_observation=heterogeneous_observation,observed_heldout_delta=obs,
                    true_delta=truth["delta_fc"],true_baseline_fc=truth["baseline_fc"],
                    true_changed_fc=truth["changed_fc"])
        try:
            est=attribute(profile(w0,f0),profile(w,arr),**args)
        except ValueError as e:
            rows.append(dict(**shared,status=str(e)));write("attribution.csv",rows);continue
        np.savez_compressed(out/f"{s}_counterfactuals.npz",true=truth["coalition_fc"],fitted=est["coalition_fc"])
        rows.append(dict(**shared,status="ok",fitted_delta=est["delta_fc"],
            fitted_baseline_fc=est["baseline_fc"],fitted_changed_fc=est["changed_fc"],
            closure_error=est["delta_fc"]-sum(est["components"].values()),
            **{"true_"+k:v for k,v in truth["components"].items()},
            **{"fitted_"+k:v for k,v in est["components"].items()}))
        write("attribution.csv",rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--estimator",choices=("oracle","ridge","alternating","joint_cg","joint_posterior","joint_adaptive","joint_calibrated","joint_calibrated_em","joint_calibrated_warm","joint_spectral"),default="ridge")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--refresh",type=int,default=25)
    p.add_argument("--map-steps",type=int,default=100)
    p.add_argument("--regularization",type=float,default=.1)
    p.add_argument("--dynamics-weight",type=float,default=.02)
    p.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=["baseline","source","pathway","receiver","lag","gating","vascular","null"])
    p.add_argument("--replicate-runs",type=int,default=8)
    p.add_argument("--replicate-frames",type=int,default=768)
    p.add_argument("--train-runs",type=int,default=4)
    p.add_argument("--frames",type=int,default=192)
    p.add_argument("--hemodynamics",choices=("known","regional_misspecified"),default="known")
    p.add_argument("--independent-subjects",action="store_true")
    p.add_argument("--heterogeneous-observation",action="store_true")
    a=p.parse_args();torch.set_num_threads(1)
    run(a.out_dir,**{k:v for k,v in vars(a).items() if k!="out_dir"})

if __name__=="__main__":main()
