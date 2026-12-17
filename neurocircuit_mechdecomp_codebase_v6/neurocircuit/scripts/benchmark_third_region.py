"""Oracle test of explicit third-region modulation in the actual NMD model.

Independent simulation with a third region that has both an additive pathway
and a possible multiplicative effect on one other pathway. No HRF inversion
is attempted here. Fixed graph and known candidate triplet are supplied.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import expm
import torch

from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.training.losses import latent_dynamics_loss
from neurocircuit.utils.seed import seed_all

SCENARIOS=("baseline","gating","source","additive")
TRIPLET=(3,0,2)
N=5
L=7


def generate_world(scenario,seed=0,runs=6,frames=192):
    if scenario not in SCENARIOS or runs<3 or frames<32:
        raise ValueError("invalid oracle simulation specification")
    rng=np.random.default_rng(seed)
    C=np.zeros((N,N,L))
    C[0,2,2]=.32
    C[1,2,4]=.20
    C[3,2,1]=.12
    C[0,4,4]=.15
    C[1,4,2]=.25
    route=C.sum(-1)>0
    beta=1.2 if scenario=="gating" else 0.
    if scenario=="additive":
        C[3,2,1]=.30
    dyn=np.zeros((N,N),dtype=bool)
    dyn[2,4]=dyn[4,2]=True
    A=np.zeros((N,N))
    A[4,2]=.07
    A[2,4]=.06
    A-=np.diag(np.abs(A).sum(1)+np.array([.4,.5,.55,.47,.5]))
    ad=expm(A)
    bd=np.linalg.solve(A,ad-np.eye(N))
    innov=np.array([.50,.48,.06,.62,.06])
    if scenario=="source":
        innov[0]*=.5
    warm=48
    x=np.zeros((runs,N,frames+warm))
    eps=rng.standard_normal(x.shape)
    for t in range(x.shape[-1]-1):
        ix=t-np.arange(L)
        hist=x[:,:,np.maximum(ix,0)]*(ix[None,None,:]>=0)
        # Independently calculated nonlinear gate; reference at zero modulator.
        g=np.exp(1.5*np.tanh(beta*np.tanh(x[:,3,t])/1.5))
        u=np.einsum("ijl,bil->bj",C,hist)
        u[:,2]+=(g-1)*np.einsum("l,bl->b",C[0,2],hist[:,0])
        x[:,:,t+1]=x[:,:,t]@ad.T+u@bd.T+eps[:,:,t]*innov
    return x[:,:,warm:],route,dyn,A,C,beta


def fit(scenario,seed,*,gated=True,steps=1000,n_train=4,runs=6,frames=192,lr=.008):
    x,route,dyn,A,C,beta=generate_world(scenario,seed,runs,frames)
    seed_all(seed)
    model=NeurocircuitMechDecomp(N,attention_mode="persistent_kernel",
         lag_embedding_mode="seconds",max_lag_seconds=6.,
         ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
         input_coupling="identity",include_systemic_observation=False,
         modulator_triplets=[TRIPLET] if gated else None)
    x=torch.as_tensor(x,dtype=torch.float32)
    rt,dm=torch.tensor(route),torch.tensor(dyn)
    model.initialize_routing_(rt)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss=latent_dynamics_loss(model,x[:n_train],rt,tr_seconds=1.,
                   dynamics_mask=dm,burn_in=6)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        model.project_routing_()
    with torch.no_grad():
        loss,detail=latent_dynamics_loss(model,x[n_train:],rt,tr_seconds=1.,
                       dynamics_mask=dm,burn_in=6,return_details=True)
        target_mse=float(detail["residual"][:,2,6:].square().mean())
        loss=float(loss)
        out=model.route_latent(x[n_train:],rt,tr_seconds=1.)
        chat=out["effective_kernel"].numpy()
        ahat=model.ssm.effective_A_continuous(dm).numpy()
        bhat=float(model.transformer.persistent.modulation.beta[0]) if gated else 0.
        gain_hat=chat.sum(-1)
        lag_hat=float(np.dot(chat[0,2],np.arange(L))/max(gain_hat[0,2],1e-12))
    return dict(seed=seed,scenario=scenario,architecture="gated" if gated else "static",
                test_transition_mse=loss,target_transition_mse=target_mse,beta_true=beta,beta_hat=bhat,
                pathway_true=C[0,2].sum(),pathway_hat=float(gain_hat[0,2]),
                other_true=C[1,2].sum(),other_hat=float(gain_hat[1,2]),
                additive_true=C[3,2].sum(),additive_hat=float(gain_hat[3,2]),
                lag_true=2.,lag_hat=lag_hat,
                kernel_rmse=float(np.sqrt(np.mean((chat[route]-C[route])**2))),
                A_rmse=float(np.sqrt(np.mean((ahat-A)**2))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=list(SCENARIOS))
    p.add_argument("--architectures",nargs="+",choices=("gated","static"),default=["gated","static"])
    p.add_argument("--threads",type=int,default=1)
    args=p.parse_args()
    if min(args.seeds,args.steps,args.threads)<1:
        raise ValueError("positive run counts required")
    torch.set_num_threads(args.threads)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in range(args.seed,args.seed+args.seeds):
        for scenario in args.scenarios:
            for arch in args.architectures:
                print(seed,scenario,arch,flush=True)
                rows.append(fit(scenario,seed,gated=arch=="gated",steps=args.steps))
                with (out/"metrics.csv").open("w",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=="__main__":
    main()
