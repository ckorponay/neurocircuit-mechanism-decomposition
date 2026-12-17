"""Exact small-circuit Gaussian smoothing and covariance-aware generalized EM.

This is a reference implementation for static persistent-lag NMD, with fixed
HRFs and known/externally estimated vascular signals. The whole trajectory is
conditioned on observations by solving a Gaussian precision system. The dense
posterior covariance is intentionally limited to small benchmarks; this is
offline inference, not a causal forecast or a full-atlas production solver.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
import torch


@dataclass
class GaussianPosterior:
    mean: np.ndarray            # [run, region, time]
    covariance: np.ndarray      # common across runs; [time*region, time*region]
    log_likelihood: float       # summed over runs
    observation_residual_var: np.ndarray  # per-region expected squared residual
    transition_moment: np.ndarray         # E[[x_next, x_t, ..., x_(t-L+1)] outer]


def _variance(value, n, name):
    a = np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)).copy()
    if np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise ValueError(f"{name} must be positive and finite")
    return a


def transition_blocks(ad, bd, kernel):
    """Discrete coefficients F[l,target,source]; kernel is [source,target,lag]."""
    f = np.einsum("ji,kil->ljk", bd, kernel)
    f[0] += ad
    return f


def _operators(blocks, hrf, frames):
    lags, n, _ = blocks.shape
    D = sparse.eye(frames*n, format="csr")
    # Independent broad prior over the initial lag history, since pre-scan
    # neural states are unobserved. Subsequent transitions use full history.
    for lag, block in enumerate(blocks):
        shift = lag + 1
        rows = np.arange(lags, frames)
        S = sparse.coo_matrix((np.ones(len(rows)), (rows, rows-shift)),
                             shape=(frames, frames)).tocsr()
        D = D - sparse.kron(S, block, format="csr")
    H = sparse.csr_matrix((frames*n, frames*n))
    for k in range(min(hrf.shape[1], frames)):
        S = sparse.diags(np.ones(frames-k), -k, shape=(frames, frames), format="csr")
        H += sparse.kron(S, sparse.diags(hrf[:, k]), format="csr")
    return D, H


def smooth_gaussian(y_clean, blocks, hrf, process_var, observation_var, *,
                    initial_var=1., max_variables=3000):
    """Posterior mean and covariance with a Gaussian lagged linear state model.

    y_clean [run, region, time] has the externally specified systemic
    waveform removed. hrf [region, lag] is a fixed causal observation kernel.
    blocks [lag, target, source] specifies discrete transitions, including
    recurrent dynamics in block zero. Noise variances are per-region and in
    sampled discrete units. All runs share parameters and posterior covariance.
    """
    y = np.asarray(y_clean, dtype=np.float64)
    f = np.asarray(blocks, dtype=np.float64)
    h = np.asarray(hrf, dtype=np.float64)
    if y.ndim != 3 or f.ndim != 3:
        raise ValueError("expected y [run,region,time], blocks [lag,target,source]")
    batch, n, T = y.shape
    L = f.shape[0]
    if (batch < 1 or L < 1 or T <= L or f.shape[1:] != (n,n)
            or h.ndim != 2 or h.shape[0] != n or h.shape[1] < 1):
        raise ValueError("incompatible dimensions or insufficient lag history")
    if T*n > max_variables:
        raise ValueError("dense reference posterior exceeds max_variables; use the existing MAP estimator for larger problems")
    if not all(np.isfinite(a).all() for a in (y,f,h)):
        raise ValueError("nonfinite observation or model")
    q, r, q0 = (_variance(a,n,name) for a,name in
                ((process_var,"process variance"),(observation_var,"observation variance"),(initial_var,"initial variance")))
    D, H = _operators(f,h,T)
    qflat = np.concatenate([np.tile(q0,L), np.tile(q,T-L)])
    rflat = np.tile(r,T)
    flat = y.transpose(0,2,1).reshape(batch,T*n)
    prior = D.T @ D.multiply((1/qflat)[:,None])
    precision = prior + H.T @ H.multiply((1/rflat)[:,None])
    J = precision.toarray()
    J = (J + J.T)*.5
    factor = linalg.cho_factor(J, lower=True, check_finite=False)
    rhs = H.T @ (flat.T/rflat[:,None])
    mean = linalg.cho_solve(factor,rhs,check_finite=False).T
    covariance = linalg.cho_solve(factor,np.eye(T*n),check_finite=False)
    covariance = (covariance+covariance.T)*.5
    logdet_j = 2*np.log(np.diag(factor[0])).sum()
    # D is block lower triangular with identity on its diagonal.
    ll = -.5*(np.sum(flat**2/rflat) - np.sum(mean.T*rhs)
              + batch*(np.log(qflat).sum()+np.log(rflat).sum()+logdet_j+T*n*np.log(2*np.pi)))
    # Expected observation residual energy, including posterior uncertainty.
    error = flat - (H@mean.T).T
    obs_cov_diag = np.asarray(H.multiply(H@covariance).sum(axis=1)).ravel()
    obs_var = (error**2+obs_cov_diag[None,:]).reshape(batch,T,n).mean(axis=(0,1))
    # Average sufficient statistic for all transitions with complete history.
    times = np.arange(L,T)[:,None] - np.arange(L+1)[None,:]
    idx = (times[:,:,None]*n+np.arange(n)[None,None,:]).reshape(T-L,-1)
    v = mean[:,idx].reshape(-1,idx.shape[-1])
    moment = v.T@v/len(v) + covariance[idx[:,:,None],idx[:,None,:]].mean(0)
    return GaussianPosterior(mean.reshape(batch,T,n).transpose(0,2,1),
                             covariance,float(ll),obs_var,moment)


def _model_blocks(model, route, dyn, tr, lag_seconds):
    head = model.transformer.persistent
    if head is None or head.modulation is not None or model.ssm.input_coupling!="identity":
        raise ValueError("Gaussian smoothing requires the static persistent kernel with identity coupling")
    kernel = head.effective_kernel(route, lag_seconds)
    ad, bd = model.dynamics_matrices(tr_seconds=tr,dynamics_mask=dyn)
    f = torch.einsum("ji,kil->ljk",bd,kernel)
    # No in-place mutation of differentiable matrices.
    return torch.cat(((f[0]+ad).unsqueeze(0),f[1:]),dim=0)


def expected_transition_variance(blocks, moment):
    """Diagonal of E[(x_next - F history)(...)^T] from posterior moment."""
    _, n, _ = blocks.shape
    W = torch.cat((torch.eye(n,device=blocks.device,dtype=blocks.dtype),
                  -blocks.permute(1,0,2).reshape(n,-1)),dim=1)
    return ((W@moment)*W).sum(1)


@dataclass
class GaussianEMFit:
    process_var: np.ndarray
    observation_var: np.ndarray
    history: list[dict]
    lag_seconds: np.ndarray

    def infer(self, model, y_clean, hrf, route, dyn, tr, *, max_variables=3000):
        p = next(model.parameters())
        grid = torch.as_tensor(self.lag_seconds,dtype=p.dtype,device=p.device)
        with torch.no_grad():
            f = _model_blocks(model,route,dyn,tr,grid).cpu().numpy()
        return smooth_gaussian(y_clean,f,hrf,self.process_var,self.observation_var,
                               max_variables=max_variables)


def fit_gaussian_em(model, y_clean, hrf, route, dyn, tr, *, em_iterations=40,
                    m_steps=25, lr=.01, initial_process_sd=.2,
                    initial_observation_sd=.05, learn_observation=True,
                    max_variables=3000, variance_floor=1e-6):
    """Fit the integrated static kernel with covariance-aware generalized EM.

    Neither neural trajectories nor true A, Q, or R initialize the estimator.
    The observation variance can be fixed to a user-specified value for a
    privileged diagnostic. Default behavior estimates both diagonal variances.
    A candidate M-step is accepted only if the expected weighted transition
    loss decreases on the current posterior sufficient statistics.
    """
    if (model.transformer.persistent is None or model.transformer.persistent.modulation is not None
            or model.ssm.input_coupling!="identity"
            or model.ssm.parameterization!="continuous"):
        raise ValueError("Gaussian EM requires the static persistent kernel with identity continuous input")
    if min(em_iterations,m_steps) < 1 or lr <= 0 or variance_floor <= 0:
        raise ValueError("invalid EM settings")
    y = np.asarray(y_clean,dtype=np.float64)
    if y.ndim != 3 or tr <= 0:
        raise ValueError("invalid observations or TR")
    n = y.shape[1]
    p = next(model.parameters())
    grid_np = np.arange(int(np.floor(model.transformer.max_lag_seconds/tr+1e-9))+1)*tr
    grid = torch.as_tensor(grid_np,device=p.device,dtype=p.dtype)
    q = _variance(initial_process_sd,n,"initial process SD")**2
    r = _variance(initial_observation_sd,n,"initial observation SD")**2
    history = []
    # The caller initializes the routing mask once, before fitting.
    params = [v for v in model.parameters() if v.requires_grad]
    for epoch in range(em_iterations):
        with torch.no_grad():
            f = _model_blocks(model,route,dyn,tr,grid).cpu().numpy()
        post = smooth_gaussian(y,f,hrf,q,r,max_variables=max_variables)
        S = torch.as_tensor(post.transition_moment,device=p.device,dtype=p.dtype)
        qt = torch.as_tensor(q,device=p.device,dtype=p.dtype)

        def residual():
            return expected_transition_variance(_model_blocks(model,route,dyn,tr,grid),S)

        # Conditional M-step for A/kernel at fixed current noise variances.
        with torch.no_grad():
            best = float((residual()/qt).mean())
            best_state = [v.detach().clone() for v in params]
        opt = torch.optim.Adam(params,lr=lr)
        for _ in range(m_steps):
            opt.zero_grad()
            objective = (residual()/qt).mean()
            if not torch.isfinite(objective):
                break
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params,10.)
            opt.step()
            model.project_routing_()
            with torch.no_grad():
                val = float((residual()/qt).mean())
                if np.isfinite(val) and val < best:
                    best = val
                    best_state = [v.detach().clone() for v in params]
        with torch.no_grad():
            for v, saved in zip(params,best_state):
                v.copy_(saved)
            q = residual().detach().cpu().numpy().astype(np.float64).clip(min=variance_floor)
        if learn_observation:
            r = post.observation_residual_var.clip(min=variance_floor)
        history.append(dict(iteration=epoch+1,log_likelihood=post.log_likelihood,
                            process_var=q.tolist(),observation_var=r.tolist(),
                            weighted_transition_loss=best))
    result = GaussianEMFit(q,r,history,grid_np)
    final = result.infer(model,y,hrf,route,dyn,tr,max_variables=max_variables)
    history.append(dict(iteration=em_iterations+1,log_likelihood=final.log_likelihood,
                        process_var=q.tolist(),observation_var=r.tolist()))
    return result
