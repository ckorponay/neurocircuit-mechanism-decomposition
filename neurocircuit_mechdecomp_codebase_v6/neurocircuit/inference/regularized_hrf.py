"""Experimental, fixed-HRF inverse solvers. No circular convolution.

Ridge uses a parcel-independent Gaussian difference prior. Joint CG uses
the entire persistent lag operator, holding any third-region gates fixed
during each linear solve. The latter is exact for a static persistent model
(up to CG tolerance), conditional, not an exact nonlinear/gated posterior.
Neither assumes that the supplied HRF is the true HRF.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from neurocircuit.models.observation_model import causal_hrf_convolution


def _design(h, t):
    ix = torch.arange(t, device=h.device)
    lag = ix[:, None] - ix[None, :]
    return h[..., lag.clamp(0, h.shape[-1]-1)] * ((lag >= 0) & (lag < h.shape[-1]))


def _setup(model, y, hrf_kernel, tr_seconds, hrf_gain=None, **vascular):
    if y.ndim != 3 or y.shape[-1] < 2 or not torch.isfinite(y).all():
        raise ValueError("expected finite [B,R,T] with T >= 2")
    h = hrf_kernel.to(y)
    if h.ndim == 2:
        h = h[None].expand(y.shape[0], -1, -1)
    if h.ndim != 3 or h.shape[:2] != y.shape[:2] or not torch.isfinite(h).all():
        raise ValueError("invalid HRF")
    kw = dict(hrf_kernel=hrf_kernel, tr_seconds=tr_seconds, hrf_gain=hrf_gain, **vascular)
    sys = model.observe_latent(torch.zeros_like(y), **kw)["systemic_bold"]
    if hrf_gain is not None:
        h = h * hrf_gain.to(y).reshape(-1, y.shape[1], 1)
    return h, y-sys, kw


@torch.no_grad()
def infer_ridge(model, y_observed, anat_mask=None, *, hrf_kernel, tr_seconds,
                regularization=.1, l2_weight=1e-3, observation_sd=None,
                hrf_gain=None, systemic_waveform=None, vascular_delay_seconds=None,
                vascular_amplitude=None, **unused):
    """Exact independent posterior mean; optional conditional posterior diagonal.

    The objective is ||y-Hx||² + regularization*||diff(x)||² + l2_weight*||x||².
    If supplied, observation_sd scales conditional Gaussian posterior
    variance. No HRF uncertainty or estimated circuit enters this prior.
    """
    if regularization < 0 or l2_weight <= 0 or (observation_sd is not None and observation_sd < 0):
        raise ValueError("invalid ridge penalties or observation noise")
    y = y_observed
    h, yc, kw = _setup(model, y, hrf_kernel, tr_seconds, hrf_gain,
        systemic_waveform=systemic_waveform, vascular_delay_seconds=vascular_delay_seconds,
        vascular_amplitude=vascular_amplitude)
    T = y.shape[-1]
    # Chunk parcels to bound peak memory on long scans; share the same causal convention.
    ident = torch.eye(T, dtype=torch.float64, device=y.device)
    D = ident[1:] - ident[:-1]
    prior = regularization*(D.T@D) + l2_weight*ident
    xs, variances = [], []
    for start in range(0, y.shape[1], 16):
        H = _design(h[:, start:start+16].double(), T)
        ht = H.transpose(-1, -2)
        chol = torch.linalg.cholesky(ht@H + prior)
        x = torch.cholesky_solve(ht@yc[:,start:start+16].double().unsqueeze(-1), chol)
        xs.append(x.squeeze(-1).to(y))
        if observation_sd is not None:
            variances.append((torch.cholesky_inverse(chol).diagonal(dim1=-2,dim2=-1)
                              *observation_sd**2).to(y))
    x = torch.cat(xs, dim=1)
    ret = dict(x_hat=x, observation=model.observe_latent(x,y_observed=y,**kw))
    if variances: ret["conditional_variance"]=torch.cat(variances,dim=1)
    return ret


def _hrf_adjoint(v, h):
    # H^T v: sum of future residuals; padding rather than circular wrap.
    return (F.pad(v, (0, h.shape[-1]-1)).unfold(-1,h.shape[-1],1)*h.unsqueeze(-2)).sum(-1)


def _operators(ad, bd, c, t, gate_edges=None, gates=None):
    """Linear residual and adjoint including all sampled lag coefficients.

    Gates (if present) are conditioned on the preceding state estimate.
    """
    n, _, L = c.shape
    # blocks[k] map x[t-k] to predicted x[t+1].
    blocks = torch.einsum("ij,kjl->lik",bd,c)
    blocks[0] += ad
    if gate_edges is not None:
        src,tgt=gate_edges.T
        coeff=c[src,tgt]
        bcol=bd[:,tgt]
        delta=gates[...,:-1]-1.
    def pred(x):
        out=torch.zeros_like(x[...,:-1])
        for k in range(min(L,t-1)):
            out[...,k:] += blocks[k]@x[...,:t-1-k]
            if gate_edges is not None:
                change=coeff[:,k][None,:,None]*delta[...,k:]*x[:,src,:t-1-k]
                out[...,k:] += bcol@change
        return out
    def forward(x):
        return x[...,1:]-pred(x)
    def adjoint(v):
        out=F.pad(v,(1,0))
        for k in range(min(L,t-1)):
            out[...,:t-1-k] -= blocks[k].T@v[...,k:]
            if gate_edges is not None:
                change=coeff[:,k][None,:,None]*delta[...,k:]*(bcol.T@v[...,k:])
                out[...,:t-1-k].index_add_(1,src,-change)
        return out
    return forward,adjoint


def _cg(matvec, b, x, diagonal, steps, tol):
    # A callable applies an SPD approximate inverse; tensor retains Jacobi.
    apply=diagonal if callable(diagonal) else lambda v:v/diagonal
    r=b-matvec(x); z=apply(r); p=z.clone()
    # Separate CG systems for each run; never couple different subjects.
    inner=lambda a,b:(a*b).sum((1,2),keepdim=True)
    rz=inner(r,z)
    bn=inner(b,b).sqrt().clamp_min(1e-12)
    relative=lambda v:float((inner(v,v).sqrt()/bn).max())
    restarts=0
    for i in range(steps):
        ap=matvec(p)
        alpha=rz/inner(p,ap).clamp_min(1e-30)
        x=x+alpha*p
        r=r-alpha*ap
        if relative(r)<=tol:
            # Recursive CG residuals drift in finite precision, especially
            # in the calibrated HRF inverse problem. Certify stopping against
            # the actual normal operator, not the recursively updated r.
            true_r=b-matvec(x)
            rel=relative(true_r)
            if rel<=tol:
                return x,dict(iterations=i+1,relative_residual=rel,
                              converged=True,residual_restarts=restarts)
            # Restart the conjugate search from the recomputed residual.
            # Keep the original tolerance and total iteration budget.
            if i+1<steps:
                r=true_r;z=apply(r);p=z.clone();rz=inner(r,z)
                restarts+=1
                continue
            break
        z=apply(r)
        new=inner(r,z)
        p=z+(new/rz.clamp_min(1e-30))*p
        rz=new
    # Certify even if the recursive criterion never triggered.
    rel=relative(b-matvec(x))
    return x,dict(iterations=i+1,relative_residual=rel,converged=rel<=tol,
                  residual_restarts=restarts)


def _temporal_block_preconditioner(h, ad, bd, c, obs_weight, lam, l2_weight, t):
    """SPD parcelwise temporal inverse approximation for the static model.

    Retain the complete causal HRF and self-transition/lag operators.
    Ignore cross-parcel couplings only in the preconditioner, never in
    the true normal operator, likelihood, objective or perturbation RHS.
    Chunk the factorizations to limit memory and use float64 Cholesky.
    """
    B,R=h.shape[:2]
    if B*R*t*t>50_000_000:
        raise ValueError("Temporal block preconditioner exceeds memory guard; use shorter windows or diagonal")
    blocks=torch.einsum("ij,kjl->lik",bd,c)
    blocks[0]+=ad
    self_coeff=blocks.diagonal(dim1=1,dim2=2).T.double()
    lag=torch.arange(t-1,device=h.device)[:,None]-torch.arange(t,device=h.device)[None,:]
    valid=(lag>=0)&(lag<blocks.shape[0])
    eye=torch.eye(t,device=h.device,dtype=torch.float64)
    ow=obs_weight.expand(B,R,1).double()
    dw=lam.expand(B,R,1).double()
    factors=[]
    for start in range(0,R,16):
        stop=min(start+16,R)
        H=_design(h[:,start:stop].double(),t)
        D=eye[1:]-self_coeff[start:stop,lag.clamp(0,blocks.shape[0]-1)]*valid
        block=(H.transpose(-1,-2)@H)*ow[:,start:stop,:,None]
        block+=(D.transpose(-1,-2)@D)[None]*dw[:,start:stop,:,None]
        block+=l2_weight*eye
        factors.append((start,stop,torch.linalg.cholesky(block)))
    def apply(v):
        return torch.cat([torch.cholesky_solve(v[:,a:b].double().unsqueeze(-1),L).squeeze(-1).to(v)
                          for a,b,L in factors],dim=1)
    return apply


@torch.no_grad()
def infer_joint_cg(model, y_observed, anat_mask, *, hrf_kernel, tr_seconds,
                   dynamics_mask=None, dynamics_weight=.02, l2_weight=1e-5,
                   regularization=.1, max_lag_seconds=6., n_steps=100,
                   n_outer_steps=2, tol=1e-5, posterior_draws=0,
                   observation_sd=None, observation_var=None, process_var=None, antithetic=False,
                   initial_x=None, hrf_gain=None, preconditioner="diagonal",
                   systemic_waveform=None, vascular_delay_seconds=None,
                   vascular_amplitude=None):
    """Conditional Gaussian joint MAP/mean, optionally with posterior samples.

    Includes persistent lag history in the normal operator, not a frozen
    additive drive. With gating, iteratively freezes the gates, so posterior
    samples are conditional on the final frozen gate, A, C and supplied HRF.
    Legacy scalar observation_sd scales the covariance of the penalized
    objective. Alternatively supply positive diagonal observation_var and
    discrete process_var in actual signal units. Then a normalized precision
    system is solved with exact rescaling for conditional posterior draws.
    Antithetic=True returns two symmetric draws for each random solve.
    """
    if (l2_weight<=0 or n_steps<1 or n_outer_steps<1 or
        tol<=0 or posterior_draws<0 or (posterior_draws and
        (observation_var is None and (observation_sd is None or observation_sd<=0)))):
        raise ValueError("invalid CG configuration")
    p=model.transformer.persistent
    if p is None: raise ValueError("persistent routing required")
    if preconditioner not in ("diagonal","temporal_block"):
        raise ValueError("Unknown preconditioner")
    if preconditioner=="temporal_block" and p.modulation is not None:
        raise ValueError("Temporal block solver is experimental and static-persistent only")
    y=y_observed
    h,yc,kw=_setup(model,y,hrf_kernel,tr_seconds,hrf_gain,
        systemic_waveform=systemic_waveform,vascular_delay_seconds=vascular_delay_seconds,
        vascular_amplitude=vascular_amplitude)
    T=y.shape[-1]
    weight=torch.as_tensor(dynamics_weight,dtype=y.dtype,device=y.device)
    if weight.ndim not in (0,1) or (weight.ndim==1 and weight.shape!=(y.shape[1],)) or not torch.isfinite(weight).all() or (weight<0).any():
        raise ValueError("dynamics_weight must be nonnegative scalar or per-region vector")
    if (observation_var is None)!=(process_var is None):
        raise ValueError("provide both observation_var and process_var")
    # Legacy objective uses mean losses; calibrated objective is the
    # Gaussian likelihood with absolute per-sample noise variances.
    if observation_var is None:
        lam=weight.expand(y.shape[1])[None,:,None]*T/(T-1)
        obs_weight=torch.ones_like(lam)
        sample_scale=observation_sd
    else:
        R,Q=(torch.as_tensor(v,dtype=y.dtype,device=y.device) for v in (observation_var,process_var))
        if any(v.shape!=(y.shape[1],) or not torch.isfinite(v).all() or (v<=0).any() for v in (R,Q)):
            raise ValueError("noise variances must be positive finite [R]")
        if observation_sd is not None:raise ValueError("do not mix legacy and calibrated noise")
        # Multiply the entire likelihood precision by a common scalar
        # for numerical conditioning. Posterior covariance is rescaled.
        scale=R.median()
        obs_weight=(scale/R)[None,:,None]
        lam=(scale/Q)[None,:,None]
        sample_scale=scale.sqrt()
    ad,bd=model.dynamics_matrices(tr_seconds=tr_seconds,
        dynamics_mask=anat_mask if dynamics_mask is None else dynamics_mask)
    grid=torch.arange(int(math.floor(max_lag_seconds/tr_seconds+1e-9))+1,
                      dtype=y.dtype,device=y.device)*tr_seconds
    c=p.effective_kernel(anat_mask,grid)
    x=(infer_ridge(model,y,anat_mask,regularization=regularization,**kw)["x_hat"]
       if initial_x is None and p.modulation is not None else
       (torch.zeros_like(y) if initial_x is None else initial_x.clone()))
    if x.shape!=y.shape: raise ValueError("initial_x must match y")
    rhs=_hrf_adjoint(obs_weight*yc,h)
    # diagonal of H^T H; approximate dynamics diagonal for preconditioning
    diag=_hrf_adjoint(obs_weight*torch.ones_like(y),h.square())+lam+(ad.square().T@lam)+l2_weight
    precond=(_temporal_block_preconditioner(h,ad,bd,c,obs_weight,lam,l2_weight,T)
             if preconditioner=="temporal_block" else diag)
    history=[]
    for _ in range(n_outer_steps if p.modulation is not None else 1):
        e=p.modulation.edges if p.modulation is not None else None
        g=p.modulation(x,anat_mask) if e is not None else None
        forward,adjoint=_operators(ad,bd,c,T,e,g)
        def normal(z):
            return _hrf_adjoint(obs_weight*causal_hrf_convolution(z,h),h)+adjoint(lam*forward(z))+l2_weight*z
        x,info=_cg(normal,rhs,x,precond,n_steps,tol)
        history.append(info)
    ret=dict(x_hat=x, observation=model.observe_latent(x,y_observed=y,**kw),history=history)
    if posterior_draws:
        samples=[]; convergence=[]
        for _ in range(posterior_draws):
            # RHS perturbation has covariance sigma² * normal.
            noise=(_hrf_adjoint(obs_weight.sqrt()*torch.randn_like(y),h)
                   +adjoint(lam.sqrt()*torch.randn_like(y[...,:-1]))
                   +math.sqrt(l2_weight)*torch.randn_like(y))
            z,info=_cg(normal,noise,torch.zeros_like(y),precond,n_steps,tol)
            samples.append(x+sample_scale*z)
            if antithetic:samples.append(x-sample_scale*z)
            convergence.append(info)
        ret.update(posterior_samples=torch.stack(samples),posterior_history=convergence)
    return ret
