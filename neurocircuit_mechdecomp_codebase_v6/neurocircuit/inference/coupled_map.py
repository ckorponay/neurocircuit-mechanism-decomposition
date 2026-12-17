"""Retrospective MAP with differentiable routing during latent-state updates.

Experimental alternative to the frozen-drive alternating E-step. This
optimizes the same observation and dynamics residuals, while recomputing
drive (including endogenous third-region gates) from the candidate state
on every step. Circuit and hemodynamic parameters remain fixed throughout
inference. It estimates a point trajectory, not posterior covariance.
"""
from __future__ import annotations

import torch

from neurocircuit.inference.map_state_estimator import _dynamics_prediction


def infer_latent_states_coupled(
    model, y_observed, anat_mask, *, tr_seconds, hrf_kernel,
    hrf_gain=None, systemic_waveform=None, vascular_delay_seconds=None,
    vascular_amplitude=None, initial_x=None, n_steps=200, lr=.05,
    observation_weight=1., dynamics_weight=.02, l2_weight=1e-5,
    max_lag_seconds=None, dynamics_mask=None, return_pi=False,
    burn_in=0,
):
    """Optimize the full nonlinear state residual with model weights frozen.

    burn_in excludes startup transitions from the dynamics loss only.
    The complete BOLD sequence is used for retrospective inference.
    """
    if (y_observed.ndim!=3 or n_steps<1 or lr<=0 or min(observation_weight,
            dynamics_weight,l2_weight)<0 or burn_in<0 or burn_in>=y_observed.shape[-1]-1):
        raise ValueError("invalid coupled inference settings")
    dyn = anat_mask if dynamics_mask is None else dynamics_mask
    kw = dict(hrf_kernel=hrf_kernel,tr_seconds=tr_seconds,hrf_gain=hrf_gain,
              systemic_waveform=systemic_waveform,vascular_delay_seconds=vascular_delay_seconds,
              vascular_amplitude=vascular_amplitude,y_observed=y_observed)
    training = model.training
    pars = list(model.parameters())
    flags = [p.requires_grad for p in pars]
    try:
        model.eval()
        # Do not accumulate parameter gradients during an E-step.
        for p in pars:
            p.requires_grad_(False)
        with torch.no_grad():
            A,B = model.dynamics_matrices(tr_seconds=tr_seconds,dynamics_mask=dyn)
            if initial_x is None:
                initial_x = y_observed-model.observe_latent(torch.zeros_like(y_observed),**kw)["systemic_bold"]
            elif initial_x.shape!=y_observed.shape:
                raise ValueError("initial_x must match y_observed")
        x = torch.nn.Parameter(initial_x.detach().clone())
        opt = torch.optim.Adam([x],lr=lr)
        history = []

        def evaluate(z):
            obs = model.observe_latent(z,**kw)
            route = model.route_latent(z,anat_mask,tr_seconds=tr_seconds,
                     max_lag_seconds=max_lag_seconds,return_pi=False)
            resid = z[...,1:]-_dynamics_prediction(z,A,B,route["drive"])
            lo = obs["residual"].square().mean()
            ld = resid[...,burn_in:].square().mean()
            obj = observation_weight*lo+dynamics_weight*ld+l2_weight*z.square().mean()
            return obj,lo,ld

        # Keep the best trajectory reached, including the initial state.
        with torch.no_grad():
            best = float(evaluate(x)[0])
            best_x = x.detach().clone()
        for step in range(n_steps):
            opt.zero_grad()
            obj,lo,ld = evaluate(x)
            if not torch.isfinite(obj):
                raise RuntimeError("nonfinite coupled latent objective")
            score = float(obj.detach())
            if score<best:
                best,best_x = score,x.detach().clone()
            if step==0 or (step+1)%50==0 or step==n_steps-1:
                history.append(dict(step=step+1,loss=score,observation_loss=float(lo.detach()),
                                    dynamics_loss=float(ld.detach())))
            obj.backward()
            opt.step()
        with torch.no_grad():
            score = float(evaluate(x)[0])
            if score<best:
                best,best_x = score,x.detach().clone()
            obs = model.observe_latent(best_x,**kw)
            route = model.route_latent(best_x,anat_mask,tr_seconds=tr_seconds,
                     max_lag_seconds=max_lag_seconds,return_pi=return_pi)
            resid = best_x[...,1:]-_dynamics_prediction(best_x,A,B,route["drive"])
        return dict(x_hat=best_x,transformer=route,observation=obs,A_d=A,B_d=B,
                    dynamics_residual=resid,history=history,best_objective=best)
    finally:
        for p,flag in zip(pars,flags):
            p.requires_grad_(flag)
        model.train(training)
