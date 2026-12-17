"""Oracle diagnostic: disentangle recurrent-A estimation from routing expressivity.

Every trained stage uses the same training/test runs and burn-in. Static kernels
learn separate nonnegative coefficients for each anatomical source/target/lag.
These are sampled-grid diagnostics, not a replacement portable attention head.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.models.ssm_head import exact_zoh_discretize
from neurocircuit.models.transformer_head import lagged_windows
from neurocircuit.synthetic.mechanism_world import (
    generate, N_REGIONS, SOURCE, TARGET, OTHER_SOURCE, SCENARIOS,
)
from neurocircuit.synthetic.persistent_kernel import (
    fit_positive_known_A, factor_effective_kernel, static_prediction,
)
from neurocircuit.utils.seed import seed_all

STAGES = ("nnls_fixed_A", "v4_fixed_A", "static_fixed_A", "static_joint", "v4_joint")
DEFAULT_SCENARIOS = ("baseline", "source", "pathway", "receiver", "lag", "recurrent")
READOUTS = ("source_rms", "edge", "other_edge", "gain", "lag", "recurrent")


def _np(t):
    return t.detach().cpu().numpy()


def _rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


def _centroid(q, grid):
    mass = q.sum(-1)
    return np.divide((q*grid).sum(-1), mass, out=np.zeros_like(mass), where=mass > 1e-12)


def _score(w, stage, seed, A, C, q, x_test, prediction, burn, train_loss, steps):
    mass = C.sum(-1)
    gain = mass.sum(0)
    truth_mass = w.effective.sum(-1)
    truth_gain = truth_mass.sum(0)
    mask = w.route_mask
    active = mask.any(0)
    A_mask = w.dynamics_mask.T | np.eye(len(A), dtype=bool)
    lags = _centroid(q, w.lag_seconds)
    true_lags = _centroid(w.routing, w.lag_seconds)
    row = dict(scenario=w.scenario, stage=stage, seed=seed, tr=w.tr, burn=burn,
        trained_steps=steps, initial_loss=train_loss[0], final_loss=train_loss[-1],
        test_transition_mse=_rmse(prediction, x_test[..., burn+1:])**2,
        A_rmse=_rmse(A[A_mask], w.A_c[A_mask]),
        kernel_rmse=_rmse(C[mask], w.effective[mask]),
        edge_rmse=_rmse(mass[mask], truth_mass[mask]),
        gain_rmse=_rmse(gain[active], truth_gain[active]),
        routing_mass_mae=float(np.abs(q.sum(-1)[mask]-w.routing.sum(-1)[mask]).mean()),
        lag_mae_seconds=float(np.abs(lags[mask]-true_lags[mask]).mean()),
        off_mask_fraction=float(np.abs(C[~mask]).sum()/max(np.abs(C).sum(), 1e-12)),
        estimated_source_rms=float(np.sqrt(np.mean(x_test[:,SOURCE,burn:]**2))),
        true_source_rms=float(np.sqrt(np.mean(x_test[:,SOURCE,burn:]**2))),
        estimated_edge=float(mass[SOURCE,TARGET]), true_edge=float(truth_mass[SOURCE,TARGET]),
        estimated_other_edge=float(mass[OTHER_SOURCE,TARGET]), true_other_edge=float(truth_mass[OTHER_SOURCE,TARGET]),
        estimated_gain=float(gain[TARGET]), true_gain=float(truth_gain[TARGET]),
        estimated_lag=float(lags[SOURCE,TARGET]), true_lag=float(true_lags[SOURCE,TARGET]),
        estimated_peak=float(w.lag_seconds[q[SOURCE,TARGET].argmax()]),
        estimated_recurrent=float(A[5,4]), true_recurrent=float(w.A_c[5,4]))
    if not all(np.isfinite(v) for v in row.values() if isinstance(v,float)):
        raise RuntimeError("nonfinite score")
    return row


def fit_stage(w, *, stage, seed, n_train, steps=1000, lr=.003, device="cpu"):
    if stage not in STAGES or not 1 <= n_train < len(w.x) or steps < 1 or lr <= 0:
        raise ValueError("invalid stage, split or optimization settings")
    seed_all(seed)
    mask = w.route_mask
    burn = max(len(w.lag_seconds)-1, w.hrf.shape[1]-1)
    if burn >= w.x.shape[-1]-1:
        raise ValueError("too few frames")
    train, test = w.x[:n_train], w.x[n_train:]
    if stage == "nnls_fixed_A":
        C = fit_positive_known_A(w, n_train, burn=burn)
        _, q = factor_effective_kernel(C)
        A = w.A_c.copy()
        # One analytic fit, not gradient steps. Report achieved discrete MSE
        # as both endpoints, since no comparable iteration history exists.
        loss = _rmse(static_prediction(w,C,A,train,burn), train[...,burn+1:])**2
        history = [loss]
        prediction = static_prediction(w,C,A,test,burn)
        row = _score(w,stage,seed,A,C,q,test,prediction,burn,history,0)
    else:
        fixed = stage.endswith("fixed_A")
        dynamic = stage.startswith("v4_")
        n = len(w.A_c)
        L = len(w.lag_seconds)
        flt = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        anat = torch.as_tensor(mask, dtype=torch.bool, device=device)
        dyn = torch.as_tensor(w.dynamics_mask, dtype=torch.bool, device=device)
        xtr, xtest, Atrue = map(flt, (train,test,w.A_c))
        eye = torch.eye(n, dtype=xtr.dtype, device=device)
        # Match the existing v4 initialization/architecture for both dynamic
        # stages. Static stages reuse the exact same stable A parameterization.
        model = NeurocircuitMechDecomp(n, d_model=24, lag_interaction_dim=8,
            lag_embedding_mode="seconds", max_lag_seconds=6.,
            attention_mode="edge_conditioned_sparse", legacy_oldest_first=False,
            ssm_parameterization="continuous", continuous_stability_mode="diagonal_dominant",
            input_coupling="diagonal", temporal_kernel_size=L,
            include_systemic_observation=False).to(device)
        if dynamic:
            params = list(model.transformer.parameters()) + [model.ssm.gain_raw]
            static = None
        else:
            # Exactly 0.1 total incoming gain at each active target, matching
            # integrated v4's initial input gain; uniform source-and-lag mass.
            start = mask[:,:,None] * np.ones((1,1,L))
            start = .1 * start / np.maximum(start.sum((0,2))[None,:,None],1)
            static = torch.nn.Parameter(flt(start))
            params = [static]
        if not fixed:
            params += [model.ssm.A_offdiag, model.ssm.decay_raw]
        else:
            # Actual A never enters a joint stage, even as initialization.
            fixed_matrices = exact_zoh_discretize(Atrue, eye, w.tr)
        opt = torch.optim.Adam(params, lr=lr)

        def calc(x, *, summaries=False):
            A = Atrue if fixed else model.ssm.effective_A_continuous(dyn)
            Ad, integral = fixed_matrices if fixed else exact_zoh_discretize(A,eye,w.tr)
            if dynamic:
                b = model.ssm.input_matrix()
                routed = model.route_latent(x,anat,tr_seconds=w.tr,max_lag_seconds=6.,return_pi=summaries)
                u = torch.einsum("jk,bkt->bjt",b,routed["drive"])
                if summaries:
                    # [B,T,routed_target,source,lag] to [source,target,lag].
                    q = routed["pi"][:,burn:-1].mean((0,1)).transpose(0,1)
                    C = torch.einsum("jk,ikl->ijl",b,q)
            else:
                C = static * anat[:,:,None]
                u = torch.einsum("ijl,bitl->bjt",C,lagged_windows(x,L))
                if summaries:
                    q = C/C.sum((0,2),keepdim=True).clamp_min(1e-12)
            p = torch.einsum("ij,bjt->bit",Ad,x[...,burn:-1])
            p = p + torch.einsum("ij,bjt->bit",integral,u[...,burn:-1])
            if summaries:
                return p,A,C,q
            return p

        history = []
        model.train()
        for k in range(steps):
            opt.zero_grad()
            p = calc(xtr)
            loss = (p-xtr[...,burn+1:]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            if static is not None:
                # Project onto the nonnegative cone; each zero is allowed.
                # No normalized softmax saturation in this diagnostic.
                with torch.no_grad():
                    static.clamp_(min=0.)
                    static.mul_(anat[:,:,None])
            if k==0 or (k+1)%50==0 or k==steps-1:
                history.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            prediction,A,C,q = map(_np,calc(xtest,summaries=True))
        row = _score(w,stage,seed,A,C,q,test,prediction,burn,history,steps)
    arrays=dict(A_hat=A,effective_hat=C,routing_hat=q, A_true=w.A_c,
        effective_true=w.effective,routing_true=w.routing,route_mask=w.route_mask,
        dynamics_mask=w.dynamics_mask,lag_seconds=w.lag_seconds,loss_history=np.array(history))
    return row, arrays


def _write(path, rows):
    if rows:
        with open(path,"w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _contrasts(rows):
    base={(r["stage"],r["seed"]):r for r in rows if r["scenario"]=="baseline"}
    out=[]
    for r in rows:
        if r["scenario"]=="baseline":
            continue
        b=base[r["stage"],r["seed"]]
        for name in READOUTS:
            true=r["true_"+name]-b["true_"+name]
            est=r["estimated_"+name]-b["estimated_"+name]
            out.append(dict(scenario=r["scenario"],stage=r["stage"],seed=r["seed"],readout=name,
                true_delta=true,estimated_delta=est,abs_error=abs(true-est),
                direction_correct=None if abs(true)<1e-8 else int(np.sign(true)==np.sign(est))))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--stages",nargs="+",choices=STAGES,default=list(STAGES[:-1]))
    p.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=list(DEFAULT_SCENARIOS))
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--runs",type=int,default=6)
    p.add_argument("--train-runs",type=int,default=4)
    p.add_argument("--frames",type=int,default=192)
    p.add_argument("--tr",type=float,default=1.)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    if min(args.seeds,args.steps,args.threads)<1 or not 1<=args.train_runs<args.runs:
        raise ValueError("invalid counts or split")
    torch.set_num_threads(args.threads)
    out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=False)
    (out/"fits").mkdir()
    (out/"config.json").write_text(json.dumps(vars(args),indent=2)+"\n")
    scenarios=list(dict.fromkeys(["baseline",*args.scenarios]))
    rows=[]
    for seed in range(args.seed,args.seed+args.seeds):
        for scenario in scenarios:
            w=generate(scenario,seed=seed,runs=args.runs,frames=args.frames,tr=args.tr)
            for stage in dict.fromkeys(args.stages):
                print(f"seed={seed} {scenario} {stage}",flush=True)
                r,arrays=fit_stage(w,stage=stage,seed=seed,n_train=args.train_runs,
                    steps=args.steps,lr=args.lr,device=args.device)
                rows.append(r)
                np.savez_compressed(out/"fits"/f"{seed}_{scenario}_{stage}.npz",**arrays)
                _write(out/"metrics.csv",rows)
                _write(out/"paired_changes.csv",_contrasts(rows))
    print(f"Completed {len(rows)} fits: {out}/metrics.csv",flush=True)


if __name__=="__main__":
    main()
