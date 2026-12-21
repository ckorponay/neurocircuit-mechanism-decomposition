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


def test_temporal_block_preconditioner_same_conditional_solution_and_draw():
    torch.manual_seed(5)
    m=model(3).double()
    route=torch.tensor([[False,True,False],[False,False,True],[True,False,False]])
    m.initialize_routing_(route)
    y=torch.randn(2,3,24,dtype=torch.float64)
    h=torch.tensor([[0.,.2,.5,.3],[0.,.4,.6,0.],[.1,.1,.4,.4]],dtype=y.dtype)
    q=torch.tensor([.02,.4,.05],dtype=y.dtype)
    r=torch.tensor([.08,.02,.5],dtype=y.dtype)
    args=dict(hrf_kernel=h,tr_seconds=.72,dynamics_mask=route,process_var=q,
              observation_var=r,n_steps=500,tol=1e-9,posterior_draws=1,antithetic=True)
    torch.manual_seed(42);a=infer_joint_cg(m,y,route,**args)
    torch.manual_seed(42);b=infer_joint_cg(m,y,route,preconditioner="temporal_block",**args)
    for result in (a,b):
        assert result["history"][-1]["converged"]
        assert result["posterior_history"][-1]["converged"]
    torch.testing.assert_close(a["x_hat"],b["x_hat"],atol=2e-7,rtol=2e-7)
    torch.testing.assert_close(a["posterior_samples"],b["posterior_samples"],atol=2e-7,rtol=2e-7)


def test_temporal_block_exact_for_uncoupled_parcels():
    m=model(3).double()
    route=torch.zeros(3,3,dtype=torch.bool)
    m.initialize_routing_(route)
    h=torch.tensor([[0.,.2,.5,.3]]*3,dtype=torch.float64)
    y=torch.randn(1,3,40,dtype=torch.float64)
    res=infer_joint_cg(m,y,route,hrf_kernel=h,tr_seconds=.72,dynamics_mask=route,
         observation_var=torch.tensor([1.,.1,.01]),process_var=torch.tensor([.01,.1,1.]),
         preconditioner="temporal_block",n_steps=5,tol=1e-9)
    assert res["history"][-1]["converged"]
    assert res["history"][-1]["iterations"]==1


def test_cg_restarts_when_recursive_residual_prematurely_passes():
    """SPD float32 example exhibiting cancellation in the true residual."""
    from neurocircuit.inference.regularized_hrf import _cg
    b=torch.tensor([[[.6653,-.5693]]],dtype=torch.float32)
    # Explicit elementwise operations avoid BLAS-dependent rounding.
    def matvec(v):
        return torch.stack((v[...,0]+.99*v[...,1],
                            .99*v[...,0]+v[...,1]),dim=-1)
    tol=1e-5
    x,short=_cg(matvec,b,torch.zeros_like(b),torch.ones_like(b),2,tol)
    assert not short["converged"] and short["relative_residual"]>tol
    x,info=_cg(matvec,b,torch.zeros_like(b),torch.ones_like(b),40,tol)
    assert info["converged"] and info["residual_restarts"]>=1
    assert 2<info["iterations"]<=40
    measured=float((b-matvec(x)).norm()/b.norm())
    assert measured<=tol
    np.testing.assert_allclose(info["relative_residual"],measured,rtol=1e-6)


def test_cg_honors_exhausted_budget():
    from neurocircuit.inference.regularized_hrf import _cg
    b=torch.tensor([[[1.,2.,3.]]],dtype=torch.float64)
    weights=torch.tensor([1.,4.,9.],dtype=b.dtype)
    _,info=_cg(lambda x:x*weights,b,torch.zeros_like(b),
               torch.ones_like(b),1,1e-12)
    assert info["iterations"]==1 and not info["converged"]
