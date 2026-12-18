import numpy as np
import torch
from neurocircuit.inference.regularized_hrf import (
    _design,_operators,_hrf_adjoint,infer_ridge,infer_joint_cg)
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.models.observation_model import causal_hrf_convolution
from neurocircuit.synthetic.gated_world import generate_gated


def model(n=5,gated=False):
    return NeurocircuitMechDecomp(n,attention_mode="persistent_kernel",
        input_coupling="identity",lag_embedding_mode="seconds",max_lag_seconds=6.,
        ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
        include_systemic_observation=False,modulator_triplets=[(3,0,2)] if gated else None)


def test_causal_design_and_adjoint():
    torch.manual_seed(0)
    x=torch.randn(2,3,13,dtype=torch.float64);h=torch.randn(2,3,5,dtype=x.dtype)
    v=torch.randn_like(x)
    hx=causal_hrf_convolution(x,h)
    torch.testing.assert_close((_design(h,13)@x.unsqueeze(-1)).squeeze(-1),hx)
    torch.testing.assert_close((hx*v).sum(),(x*_hrf_adjoint(v,h)).sum())


def test_ridge_normal_equations_and_variance():
    m=model(2);torch.manual_seed(0)
    y=torch.randn(1,2,12);h=torch.tensor([[0.,.2,.8],[0.,.6,.4]])
    res=infer_ridge(m,y,hrf_kernel=h,tr_seconds=1.,regularization=.1,
                    l2_weight=.001,observation_sd=.03)
    H=_design(h.double(),12);I=torch.eye(12,dtype=torch.float64);D=I[1:]-I[:-1]
    Q=H.transpose(-1,-2)@H+.1*D.T@D+.001*I
    expected=torch.linalg.solve(Q,H.transpose(-1,-2)@y[0].double().unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(res["x_hat"][0].double(),expected,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(res["conditional_variance"][0].double(),
        torch.linalg.inv(Q).diagonal(dim1=-2,dim2=-1)*.03**2,atol=1e-7,rtol=1e-6)


def test_complete_dynamic_operator_matches_model_and_adjoint():
    torch.manual_seed(2)
    w=generate_gated(runs=3,frames=40)
    rt,dm=torch.tensor(w.route),torch.tensor(w.dynamics)
    for gated in (False,True):
        m=model(gated=gated)
        m.initialize_routing_(rt)
        with torch.no_grad():
            if gated:m.transformer.persistent.modulation.beta.fill_(.8)
            x=torch.randn(2,5,19)
            ad,bd=m.dynamics_matrices(tr_seconds=1.,dynamics_mask=dm)
            r=m.route_latent(x,rt,tr_seconds=1.)
            d,dt=_operators(ad,bd,r["effective_kernel"],x.shape[-1],
                           r.get("modulated_edges"),r.get("edge_gate"))
            expected=x[...,1:]-m.ssm.transition_prediction(x,u=r["drive"],tr_seconds=1.,dynamics_mask=dm)
            torch.testing.assert_close(d(x),expected,atol=3e-7,rtol=3e-6)
            v=torch.randn_like(expected)
            torch.testing.assert_close((d(x)*v).sum(),(x*dt(v)).sum(),atol=1e-5,rtol=1e-5)


def test_joint_cg_solves_static_normal_equations_and_freezes_parameters():
    torch.manual_seed(7)
    m=model(2);rt=torch.tensor([[False,True],[False,False]])
    dm=torch.zeros_like(rt);m.initialize_routing_(rt);m=m.double()
    y=torch.randn(1,2,9,dtype=torch.float64)
    h=torch.tensor([[0.,.5,.5],[0.,.2,.8]],dtype=y.dtype)
    before={k:v.clone() for k,v in m.state_dict().items()}
    res=infer_joint_cg(m,y,rt,hrf_kernel=h,tr_seconds=1.,dynamics_mask=dm,
        dynamics_weight=torch.tensor([.2,.6]),l2_weight=.001,n_steps=100,tol=1e-8,
        posterior_draws=2,observation_sd=.03)
    assert res["history"][-1]["converged"]
    assert res["posterior_samples"].shape==(2,1,2,9)
    assert all(z["converged"] for z in res["posterior_history"])
    # Check independent autograd gradient of actual complete objective.
    x=res["x_hat"].detach().requires_grad_(True)
    routed=m.route_latent(x,rt,tr_seconds=1.)["drive"]
    pred=m.ssm.transition_prediction(x,u=routed,tr_seconds=1.,dynamics_mask=dm)
    obj=(causal_hrf_convolution(x,h)-y).square().mean()+((x[...,1:]-pred).square()*torch.tensor([.2,.6])[None,:,None]).mean()+.001*x.square().mean()
    (grad,)=torch.autograd.grad(obj,x)
    assert grad.abs().max()<1e-7
    for k,v in m.state_dict().items():torch.testing.assert_close(before[k],v)
