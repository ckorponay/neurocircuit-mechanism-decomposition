"""HCP-YA validation-only directly fitted striatal source/receiver hierarchy.

Use the existing population persistent checkpoint. No atlas, production-model,
HRF or group-fit changes. The four structured arms update log multipliers of
the group kernel on C/Th/A/H -> S edges with supported population mass. Other
edges, A, lag shapes and process/observation variances stay fixed. Gaussian
shrinkage priors and source/residual gauge constraints are specified below.
Fit each recording independently, twice with matched posterior random seeds.
Forecast the other three recordings using fit 1 and the source-recording HRF.
All output is aggregate and stays on the cluster. Test split remains untouched.

The structured fit is a conditional posterior-sampling EM diagnostic, using
the same weighted transition residual as the persistent neural benchmark.
It is not a biological identification proof or marginal-likelihood comparison.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ARMS = ("group", "receiver", "source", "source_receiver", "hierarchical", "unrestricted")
STRUCTURED = ARMS[1:-1]
RUNS = ("rfMRI_REST1_LR", "rfMRI_REST1_RL", "rfMRI_REST2_LR", "rfMRI_REST2_RL")
FAMILIES = ("C", "Th", "A", "H")
COMPARISONS = (("same_run_refit", 0), ("same_day_opposite_pe", 1),
               ("across_days_same_pe", 2), ("across_days_opposite_pe", 3))


class Factors:
    """Log gain on supported afferent edges, with a fixed population reference.

    In joint arms center source factors (mean 0); receiver includes global
    input gain. Residuals are orthogonal to source and receiver indicators on
    *supported* edges. Positive prior SDs specify shrinkage in log gain units.
    """
    def __init__(self, shape, support, arm, source_sd=.35, receiver_sd=.35, edge_sd=.10):
        self.ns, self.nt = shape
        self.support = np.asarray(support, dtype=bool)
        if self.support.shape != shape or arm not in STRUCTURED:
            raise ValueError("Invalid gain support or arm")
        self.i, self.j = np.nonzero(self.support)
        self.ne = len(self.i)
        if not self.support.any(0).all() or not self.support.any(1).all():
            raise ValueError("Unsupported source or receiver; inspect population kernel")
        self.arm = arm
        self.source = arm in ("source", "source_receiver", "hierarchical")
        self.receiver = arm in ("receiver", "source_receiver", "hierarchical")
        self.edge = arm == "hierarchical"
        self.ns_par = self.ns if self.source else 0
        self.nt_par = self.nt if self.receiver else 0
        self.npar = self.ns_par + self.nt_par + (self.ne if self.edge else 0)
        self.sd = np.r_[np.full(self.ns_par, source_sd), np.full(self.nt_par, receiver_sd),
                        np.full(self.ne if self.edge else 0, edge_sd)]
        if not np.isfinite(self.sd).all() or (self.sd <= 0).any():
            raise ValueError("Positive finite prior SDs required")
        self.bounds = [(-1., 1.)] * (self.ns_par+self.nt_par) + [(-.5,.5)] * (self.ne if self.edge else 0)
        if self.source and self.receiver:
            # Gram of the support incidence matrix. A connected bipartite graph
            # has exactly one additive scale ambiguity.
            D = np.zeros((self.ne, self.ns+self.nt))
            D[np.arange(self.ne), self.i] = 1.
            D[np.arange(self.ne), self.ns+self.j] = 1.
            gram = D.T@D
            if np.linalg.matrix_rank(gram) != self.ns+self.nt-1:
                raise ValueError("Disconnected support; cannot impose a single source gauge")
            if self.edge:
                self.D = D
                self.gram_inv = np.linalg.pinv(gram, hermitian=True)

    def residual_project(self, v):
        return v - self.D@(self.gram_inv@(self.D.T@v))

    def unpack(self, p):
        a, b = np.zeros(self.ns), np.zeros(self.nt)
        if self.source:
            a[:] = p[:self.ns_par]
            if self.receiver:
                a -= a.mean()
        if self.receiver:
            b[:] = p[self.ns_par:self.ns_par+self.nt_par]
        d = self.residual_project(p[-self.ne:]) if self.edge else np.zeros(self.ne)
        return a, b, d

    def logs(self, p):
        a,b,d = self.unpack(p)
        return a[self.i] + b[self.j] + d

    def pullback(self, g):
        values = []
        if self.source:
            a = np.bincount(self.i, weights=g, minlength=self.ns)
            if self.receiver:
                a -= a.mean()
            values.append(a)
        if self.receiver:
            values.append(np.bincount(self.j, weights=g, minlength=self.nt))
        if self.edge:
            values.append(self.residual_project(g))
        return np.concatenate(values)

    def matrix(self, p):
        m = np.zeros((self.ns,self.nt))
        m[self.i,self.j] = self.logs(p)
        return m


class ConditionalObjective:
    """Exact fixed-latent, fixed-A transition objective on log multipliers.

    x: posterior draws [draw, region, time].
    K: sampled reference lag kernel [source,target,lag], lag 0 first.
    Ad/Bd: exact discrete matrices [target,source].
    q: discrete innovation variance. Priors are per parameter; the conditional
    Gaussian transition sums over frames and regions, averages posterior draws.
    """
    def __init__(self, x, K, Ad, Bd, q, sources, targets, factors, burn):
        x,K,Ad,Bd,q = map(lambda u: np.asarray(u,dtype=np.float64),(x,K,Ad,Bd,q))
        draws, R, T = x.shape
        L = K.shape[-1]
        if (K.shape != (R,R,L) or Ad.shape != (R,R) or Bd.shape != (R,R)
                or q.shape != (R,) or burn < L-1 or T<=burn+1):
            raise ValueError("Invalid state/kernel/burn dimensions")
        if not all(np.isfinite(v).all() for v in (x,K,Ad,Bd,q)) or (q<=0).any():
            raise ValueError("Nonfinite transition data or nonpositive Q")
        # t runs from burn through T-2, and each window is [t,t-1,...].
        w = np.lib.stride_tricks.sliding_window_view(x,L,axis=-1)
        w = w[:,:,burn-(L-1):T-L,:][:,:,:,::-1]
        N = draws*(T-burn-1)
        w = w.transpose(0,2,1,3).reshape(N,R,L)
        xt = x[:,:,burn:-1].transpose(0,2,1).reshape(N,R)
        xn = x[:,:,burn+1:].transpose(0,2,1).reshape(N,R)
        base = w.reshape(N,R*L) @ K.transpose(0,2,1).reshape(R*L,R)
        r = xn - xt@Ad.T - base@Bd.T
        B = Bd[:,targets]
        self.G = B.T@(B/q[:,None])
        self.H = (r/q[None,:])@B
        self.draws = draws
        self.N = N
        self.f = factors
        block = K[np.ix_(sources,targets)]
        # Contributions to each striatal target, before the exact B_d mixing.
        self.D = np.einsum("nsl,sjl->jns",w[:,sources,:],block,optimize=True)
        self.base_sse = float(np.sum(r*r/q[None,:])/draws)
        self.base_r = r
        self.B = B
        self.q = q

    def __call__(self,p):
        f = self.f
        log = f.logs(p)
        mult = np.exp(log)
        delta = np.zeros((f.ns,f.nt))
        delta[f.i,f.j] = mult-1.
        drive = np.einsum("jns,sj->nj",self.D,delta,optimize=True)
        Gdrive = drive@self.G
        # Difference from the constant reference likelihood reduces cancellation.
        fit = float((np.sum(drive*Gdrive)-2*np.sum(drive*self.H))/(2*self.draws))
        g = np.einsum("jns,nj->sj",self.D,Gdrive-self.H,optimize=True)/self.draws
        grad = f.pullback(g[f.i,f.j]*mult) + p/f.sd**2
        loss = fit + .5*np.sum((p/f.sd)**2)
        return float(loss), grad

    def weighted_sse(self,p):
        delta = np.expm1(self.f.matrix(p))
        r = self.base_r - np.einsum("jns,sj->nj",self.D,delta,optimize=True)@self.B.T
        return float(np.sum(r*r/self.q[None,:])/self.draws)


def self_test():
    """Numerical gradient, gauge, planted receiver/source/edge and zero tests."""
    rng=np.random.default_rng(21)
    S,J,R,T,L=5,4,9,601,3
    src,tgt=np.arange(S),np.arange(S,R)
    K=np.zeros((R,R,L))
    K[np.ix_(src,tgt)] = rng.uniform(.02,.18,(S,J,L))
    K[0,S+1]=0.
    support=K[np.ix_(src,tgt)].sum(-1)>0
    A=np.eye(R)*.2
    B=np.eye(R); B[0,S]=.08
    q=np.full(R,.004)
    # Simulate independent driven trajectories through exact A,B with planted
    # multiplicative effects. Draws herein are independent synthetic runs.
    def generate(f,p):
        actual=K.copy();actual[np.ix_(src,tgt)]*=np.exp(f.matrix(p))[...,None]
        x=np.zeros((3,R,T))
        x[:,:,0]=rng.normal(size=(3,R))
        for t in range(T-1):
            u=sum(x[:,:,t-k]@actual[:,:,k] for k in range(min(t+1,L)))
            noise=rng.normal(scale=np.sqrt(q),size=(3,R))
            noise[:,:S]=rng.normal(size=(3,S))
            x[:,:,t+1]=x[:,:,t]@A.T+u@B.T+noise
        return x
    for arm in STRUCTURED:
        f=Factors((S,J),support,arm,source_sd=.5,receiver_sd=.5,edge_sd=.25)
        p=rng.normal(scale=.13,size=f.npar)
        if arm=="hierarchical":
            p[-f.ne:]*=.6
        x=generate(f,p)
        obj=ConditionalObjective(x,K,A,B,q,src,tgt,f,4)
        v=rng.normal(scale=.15,size=f.npar); z=rng.normal(size=f.npar);z/=np.linalg.norm(z)
        val,grad=obj(v); eps=1e-5
        np.testing.assert_allclose((obj(v+eps*z)[0]-obj(v-eps*z)[0])/(2*eps),grad@z,rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(val-.5*np.sum((v/f.sd)**2),
            .5*(obj.weighted_sse(v)-obj.base_sse),rtol=1e-9,atol=1e-8)
        out=minimize(obj,np.zeros(f.npar),jac=True,method="L-BFGS-B",bounds=f.bounds,
                     options=dict(maxiter=250,ftol=1e-10))
        assert out.success and obj(out.x)[0]<=0
        # Recovery of effective log multipliers (source innovations differ from Q
        # but their independent residuals do not alter the fitted target means).
        assert np.sqrt(np.mean((f.logs(out.x)-f.logs(p))**2))<.065, arm
        a,b,d=f.unpack(out.x)
        if f.source and f.receiver: assert abs(a.mean())<1e-12
        if f.edge: np.testing.assert_allclose(f.D.T@d,0.,atol=1e-10)
        assert np.all(f.matrix(out.x)[~support]==0)
    u=rng.normal(size=(3,8,20))
    score=compare_profiles(u,u)
    assert abs(score["same_r"]-1.)<1e-12 and score["same_mae"]==0
    assert score["advantage"]>.7 and score["other_mae"]>0
    zero=compare_profiles(np.zeros_like(u),np.zeros_like(u))
    assert zero["same_r"] is None and zero["same_mae"]==0
    print("Hierarchical objective self-test passed (four arms, gradients, recovery, gauges, support, reliability).")


def compare_profiles(u,v):
    """Mean paired/unpaired correlations and log-amplitude MAE, same slot pairs."""
    # [subjects,slots,features]; identical validity across pairs.
    keep=np.isfinite(u).all((0,1))&np.isfinite(v).all((0,1))
    n=len(u)
    if not keep.any():
        return dict(features=0,correlation_slots=0,same_r=None,other_r=None,advantage=None,
                    neutral_mae=None,same_mae=None,other_mae=None)
    u,v=u[...,keep],v[...,keep]
    err=np.abs(u[:,None]-v[None,:]).mean(-1).mean(-1)
    diag=np.eye(n,dtype=bool)
    row=dict(features=int(keep.sum()),neutral_mae=float(np.abs(u).mean()),
             same_mae=float(err[diag].mean()),other_mae=float(err[~diag].mean()))
    def norm(x):
        x=x-x.mean(-1,keepdims=True)
        d=np.linalg.norm(x,axis=-1,keepdims=True)
        return x/np.where(d>1e-12,d,np.nan)
    sim=np.einsum("ikf,jkf->ijk",norm(u),norm(v))
    valid=np.isfinite(sim).all((0,1))
    row.update(correlation_slots=int(valid.sum()),same_r=None,other_r=None,advantage=None)
    if valid.any():
        r=sim[:,:,valid].mean(-1);a=float(r[diag].mean());b=float(r[~diag].mean())
        row.update(same_r=a,other_r=b,advantage=a-b)
    return row


def reliability(features,networks):
    """Each arm: true same-recording refit, session and day comparisons."""
    rows=[]
    for arm,fs in features.items():
        # arrays [person, replicate, run, feature]; all fits are independent.
        for kind,a in fs.items():
            if kind=="network":continue
            for label,swap in COMPARISONS:
                b=np.take(a[:,::-1], [k^swap for k in range(4)],axis=2)
                rows.append(dict(arm=arm,feature=kind,comparison=label,subjects=len(a),
                                 **compare_profiles(a.reshape(len(a),8,-1), b.reshape(len(a),8,-1))))
        # Repeat the preceding cross-network convergence test, on each arm.
        a=fs["network"]; n,rep,run,net,J=a.shape
        other=np.stack([np.nanmedian(np.delete(a,k,axis=3),axis=3)
                        for k in range(net)],axis=3)
        for label,swap in COMPARISONS:
            b=np.take(other[:,::-1], [k^swap for k in range(4)],axis=2)
            rows.append(dict(arm=arm,feature="other_cortical_networks",comparison=label,subjects=n,
                             **compare_profiles(a.reshape(n,rep*run*net,J),b.reshape(n,rep*run*net,J))))
    return rows


def write_csv(path,rows):
    if not rows: return
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def run(args):
    import torch
    from neurocircuit.atlas.cbgtc_v1 import _cortical_network
    from neurocircuit.data.public import contiguous_window
    from neurocircuit.inference.regularized_hrf import infer_joint_cg
    from neurocircuit.scripts.benchmark_empirical import (
        atlas_spec,load_records,make_model,_norm,baseline_companion_radius,
        project_baseline_radius_,verify_circuit_mode)
    from neurocircuit.models.transformer_head import n_lags_for_seconds
    from neurocircuit.training.losses import latent_dynamics_loss
    from neurocircuit.utils.solver_policy import checkpoint_preconditioner,solve_cg
    torch.set_num_threads(args.threads)
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False); cfg=ck["config"]
    if (cfg["architecture"],cfg["atlas"],cfg["mode"],cfg["max_frames"],
        cfg.get("circuit_mode"),checkpoint_preconditioner(cfg))!=(
        "persistent","cbgtc_v1","neural",400,"anatomical","temporal_block"):
        raise ValueError("Expected calibrated 400-frame anatomical group checkpoint")
    ids=cfg["roi_ids"]; paths=[Path(p) for p,s in zip(cfg["paths"],cfg["splits"]) if s=="validation"]
    if len(ids)!=164 or len(cfg["paths"])!=96 or len(cfg["splits"])!=96 or len(paths)!=12:
        raise ValueError("Expected original 24-subject pilot with 12 validation scans")
    records,hrs=load_records(paths,"neural",ids)
    subjects=sorted({r.subject_id for r in records})
    index={(r.subject_id,r.run_id):i for i,r in enumerate(records)}
    if (len(subjects)!=3 or set(index)!={(s,r) for s in subjects for r in RUNS}
            or any(r.dataset!="HCP-YA" or not np.isclose(r.tr_seconds,.72) for r in records)):
        raise ValueError("Expected three validation participants, four REST runs at TR=.72")
    route,dyn=map(torch.tensor,(ck["routing_mask"],ck["dynamics_mask"]))
    rois,masks=atlas_spec("cbgtc_v1","anatomical")
    if [r.roi_id for r in rois]!=ids or not all(np.array_equal(a,b.numpy()) for a,b in zip(masks,(route,dyn))):
        raise ValueError("Group checkpoint atlas/mask mismatch")
    group=make_model("persistent",cfg["seed"],len(ids),"anatomical")
    group.load_state_dict(ck["model_state_dict"]);group.eval()
    verify_circuit_mode(group,route,dyn,"anatomical")
    tr=.72;burn=max(4,int(np.ceil(6/tr)));limit=cfg["radius_limit"] or .98
    kw=dict(tr_seconds=tr,max_lag_seconds=6.,dynamics_mask=dyn)
    noise=cfg["noise_calibration"]
    q=torch.tensor(noise["process_var"],dtype=torch.float32);obs=torch.tensor(noise["observation_var"],dtype=torch.float32)
    if any(v.shape!=(len(ids),) or not torch.isfinite(v).all() or (v<=0).any() for v in (q,obs)):
        raise ValueError("Invalid train-only noise calibration")
    def arr(t):return t.detach().cpu().numpy()
    with torch.no_grad():
        ref=group.transformer.persistent.coefficients.detach().clone()
        grid=torch.arange(n_lags_for_seconds(6.,tr),dtype=ref.dtype)*tr
        kernel=arr(group.transformer.persistent.effective_kernel(route,grid))
        A,B=map(arr,group.dynamics_matrices(tr_seconds=tr,dynamics_mask=dyn))
    src=np.array([i for i,r in enumerate(rois) if r.group in FAMILIES])
    tgt=np.array([i for i,r in enumerate(rois) if r.group=="S"])
    if len(src)!=130 or len(tgt)!=20:raise ValueError("Unexpected atlas dimensions")
    # An entirely zero population source cannot be individuated with a
    # multiplicative model; leave it untouched and report the retained count.
    block=np.ix_(src,tgt)
    active_source=((kernel.sum(-1)[block]>1e-8)&route.numpy()[block]).any(1)
    src=src[active_source]
    block=np.ix_(src,tgt)
    base=kernel.sum(-1)[block]
    support=(base>1e-8)&route.numpy()[block]
    factors={arm:Factors(base.shape,support,arm,args.source_sd,args.receiver_sd,args.edge_sd)
             for arm in STRUCTURED}
    net=np.array([_cortical_network(rois[i]) or "" for i in src])
    networks=sorted(set(net)-{""})
    if len(networks)!=7:raise ValueError("All seven cortical networks required")
    radius=baseline_companion_radius(group,route,dyn,tr)
    if not np.isfinite(radius) or radius>limit+1e-5:raise ValueError("Unstable group")
    raw=[]
    for r in records:
        w=contiguous_window(r,400,400)
        raw.append(torch.tensor(r.timeseries[:,w],dtype=torch.float32)[None])
    seeds=np.random.default_rng(48119+int(cfg["seed"])).choice(2**31-1,48,replace=False).reshape(3,4,2,2)
    residuals=[]; qc=[];forecast=[];features={arm:{} for arm in ARMS}
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=False)
    def infer(model,z,h,draws=0):
        est=solve_cg(infer_joint_cg,model.eval(),z,route,hrf_kernel=h,n_steps=40,
              preconditioner="temporal_block",context="hierarchical pilot",
              process_var=q,observation_var=obs,posterior_draws=draws,antithetic=True,**kw)
        residuals.extend(v["relative_residual"] for v in est["history"]+est.get("posterior_history",[]))
        return est
    def apply(model,f,p):
        with torch.no_grad():
            coef=model.transformer.persistent.coefficients
            multiplier=torch.ones_like(coef[:,:,0])
            ii=torch.as_tensor(src,dtype=torch.long); jj=torch.as_tensor(tgt,dtype=torch.long)
            multiplier[ii[:,None],jj[None,:]]=torch.tensor(np.exp(f.matrix(p)),dtype=coef.dtype)
            coef.copy_(ref*multiplier[...,None])
        return baseline_companion_radius(model,route,dyn,tr)
    def structured(arm,z,h,seed,initial):
        f=factors[arm];p=np.zeros(f.npar);m=copy.deepcopy(group)
        success=0;backtracks=0; nit=0
        first=None;last=None
        for outer in range(args.outer_steps):
            if outer==0:x=initial
            else:
                torch.manual_seed(int(seed[1]))
                x=arr(infer(m,z,h,1)["posterior_samples"].flatten(0,1))
            obj=ConditionalObjective(x,kernel,A,B,arr(q),src,tgt,f,burn)
            loss0=obj(p)[0];first=loss0 if first is None else first
            opt=minimize(obj,p.copy(),method="L-BFGS-B",jac=True,bounds=f.bounds,
                         options=dict(maxiter=args.maxiter,ftol=1e-9,gtol=1e-5))
            if not np.isfinite(opt.x).all() or not np.isfinite(opt.fun) or opt.fun>loss0+1e-7:
                raise RuntimeError("Invalid or worsening conditional optimization")
            success+=int(opt.success);nit+=int(opt.nit)
            # Respect stability by backtracking only the proposed *individual*
            # factors, leaving population coefficients and A unchanged.
            good=False
            for k in range(15):
                candidate=p+(opt.x-p)*(.5**k)
                rad=apply(m,f,candidate)
                if np.isfinite(rad) and rad<=limit+1e-6 and obj(candidate)[0]<=loss0+1e-7:
                    p=candidate;backtracks+=k;good=True;break
            if not good:raise RuntimeError("No stable non-worsening individual step")
            last=obj(p)[0]
        a,b,d=f.unpack(p)
        return m,a if f.source else None,b if f.receiver else None,dict(
            outer_success=success,outer_total=args.outer_steps,optimizer_iterations=nit,
            stability_backtracks=backtracks,radius=rad,conditional_first=first,conditional_last=last)
    def unrestricted(z,initial):
        m=copy.deepcopy(group);opt=torch.optim.Adam(m.parameters(),lr=1e-4)
        x=torch.tensor(initial,dtype=torch.float32);weight=1/q
        for step in range(2):
            m.train();opt.zero_grad()
            _,det=latent_dynamics_loss(m,x,route,burn_in=burn,return_details=True,**kw)
            loss=(det["residual"][...,burn:].square()*weight[None,:,None]).mean()/weight.mean()
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite unrestricted loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step();m.project_routing_()
        rad,_=project_baseline_radius_(m,route,dyn,tr,limit)
        return m.eval(),dict(outer_success=0,outer_total=0,optimizer_iterations=2,
                             stability_backtracks=0,radius=rad,conditional_first=None,conditional_last=None)
    def store(arm,p,j,rep,m,a,b):
        with torch.no_grad():
            mass=arr(m.transformer.persistent.effective_kernel(route,grid).sum(-1))[block]
        valid=support&(mass>1e-8)
        log=np.full_like(base,np.nan,dtype=float)
        log[valid]=np.log(mass[valid])-np.log(base[valid])
        centered=log-np.nanmedian(log,axis=1,keepdims=True)
        results={"edge_log_mass":log.ravel(),
                 "cortex":np.nanmedian(centered[net!=""],axis=0),
                 "network":np.stack([np.nanmedian(centered[net==k],axis=0) for k in networks])}
        if a is not None:results["source_gain"]=a
        if b is not None:results["receiver_gain"]=b
        for key,val in results.items():
            if key not in features[arm]:features[arm][key]=np.full((3,2,4,*val.shape),np.nan)
            features[arm][key][p,rep,j]=val
    # Same source-recording HRF for every candidate, including group. The
    # target prefix is normalized independently; no future samples enter inference.
    def predict(arm,m,p,j):
        src_i=index[subjects[p],RUNS[j]]
        for k in range(4):
            if k==j:continue
            dst_i=index[subjects[p],RUNS[k]]
            for anchor in (200,300):
                z=_norm(raw[dst_i],anchor)
                est=infer(m,z[...,:anchor],hrs[src_i])
                with torch.no_grad():
                    x=est["x_hat"].detach()
                    xf=m.rollout(x,route,steps=16,**kw)
                    pred=m.observe_latent(torch.cat((x,xf),-1),hrf_kernel=hrs[src_i],
                                          tr_seconds=tr)["y_hat"][...,-16:]
                    err=(pred-z[...,anchor:anchor+16]).square()
                    if not torch.isfinite(err).all():raise RuntimeError("Nonfinite forecast")
                forecast.append(dict(arm=arm,person=p,comparison=next(label for label,swap in COMPARISONS if swap==(j^k)),
                     all_mse=float(err.mean()),striatum_mse=float(err[:,tgt].mean())))
    for p in range(3):
        for j in range(4):
            i=index[subjects[p],RUNS[j]];z=_norm(raw[i]);h=hrs[i]
            # Group forecasts computed once per source run.
            store("group",p,j,0,group,None,None);store("group",p,j,1,group,None,None)
            predict("group",group,p,j)
            for rep in range(2):
                seed=seeds[p,j,rep];torch.manual_seed(int(seed[0]))
                initial=arr(infer(group,z,h,1)["posterior_samples"].flatten(0,1))
                # Verify exact lag ordering, B mixing and residual scaling against
                # the actual code, before the numerical optimizer is trusted.
                if p==j==rep==0:
                    f=factors["receiver"]
                    obj=ConditionalObjective(initial,kernel,A,B,arr(q),src,tgt,f,burn)
                    with torch.no_grad():
                        _,det=latent_dynamics_loss(group,torch.tensor(initial),route,
                            burn_in=burn,return_details=True,**kw)
                        actual=arr(det["residual"][...,burn:]).transpose(0,2,1).reshape(obj.N,-1)
                    np.testing.assert_allclose(actual,obj.base_r,rtol=2e-4,atol=2e-5)
                    check=copy.deepcopy(group)
                    v=np.linspace(-.03,.03,f.npar)
                    apply(check,f,v)
                    with torch.no_grad():
                        _, det=latent_dynamics_loss(check,torch.tensor(initial),route,
                            burn_in=burn,return_details=True,**kw)
                    measured=float((det["residual"][...,burn:].square()/q[None,:,None]).sum()/len(initial))
                    np.testing.assert_allclose(measured,obj.weighted_sse(v),rtol=2e-5,atol=2e-5)
                for arm in ARMS[1:]:
                    if arm=="unrestricted":
                        m,row=unrestricted(z,initial);a=b=None
                    else:m,a,b,row=structured(arm,z,h,seed,initial)
                    qc.append(dict(arm=arm,**row));store(arm,p,j,rep,m,a,b)
                    if rep==0:predict(arm,m,p,j)
                print(f"Validation recording {p*4+j+1}/12, independent fit {rep+1}/2 complete",flush=True)
    # Every person contributes equally to all aggregate scores.
    summary=[]
    for arm in ARMS:
        for label,_ in COMPARISONS[1:]:
            rows=[r for r in forecast if r["arm"]==arm and r["comparison"]==label]
            if len(rows)!=24:raise RuntimeError("Expected 24 matched forecasts per arm/condition")
            rec=dict(arm=arm,comparison=label,subjects=3,forecasts=len(rows))
            for k in ("all_mse","striatum_mse"):
                rec[k]=float(np.mean([np.mean([r[k] for r in rows if r["person"]==p]) for p in range(3)]))
                baseline=np.mean([r[k] for r in forecast if r["arm"]=="group" and r["comparison"]==label])
                rec[k+"_vs_group_pct"]=100*(rec[k]/baseline-1)
            summary.append(rec)
    reliability_rows=reliability({k:v for k,v in features.items() if k!="group"},networks)
    quality=[]
    for arm in ARMS[1:]:
        rs=[r for r in qc if r["arm"]==arm]
        it=sum(r["outer_total"] for r in rs)
        quality.append(dict(arm=arm,fits=len(rs),outer_optimization_success_fraction=
            sum(r["outer_success"] for r in rs)/it if it else None,
            max_radius=max(r["radius"] for r in rs),
            stability_backtracks=sum(r["stability_backtracks"] for r in rs),
            mean_optimizer_iterations=float(np.mean([r["optimizer_iterations"] for r in rs]))))
    write_csv(out/"forecast_summary.csv",summary)
    write_csv(out/"reliability.csv",reliability_rows)
    write_csv(out/"fit_qc.csv",quality)
    meta=dict(subjects=3,runs=12,frames=400,replicates=2,split="validation",group_refit=False,
              n_supported_sources=len(src),n_supported_edges=int(support.sum()),arm_parameter_counts={k:f.npar for k,f in factors.items()},
              outer_steps=args.outer_steps,source_sd=args.source_sd,receiver_sd=args.receiver_sd,
              edge_sd=args.edge_sd,solver_convergence_fraction=1.,
              max_relative_residual=float(max(residuals)),group_radius=radius,forecast_replicate=1)
    (out/"qc.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Completed:",out,flush=True)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint");p.add_argument("--out-dir")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--outer-steps",type=int,choices=(1,2),default=2)
    p.add_argument("--maxiter",type=int,default=100)
    p.add_argument("--source-sd",type=float,default=.35)
    p.add_argument("--receiver-sd",type=float,default=.35)
    p.add_argument("--edge-sd",type=float,default=.10)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.checkpoint or not a.out_dir or min(a.threads,a.maxiter)<1:p.error("checkpoint/out-dir and positive budgets required")
    run(a)


if __name__=="__main__":main()
