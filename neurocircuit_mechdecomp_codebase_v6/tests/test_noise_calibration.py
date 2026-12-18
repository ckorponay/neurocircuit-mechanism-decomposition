import numpy as np
import torch
from neurocircuit.inference.noise_calibration import calibrate_spectra,shift_hrf,bounded_variances,posterior_moments
from neurocircuit.inference.regularized_hrf import infer_joint_cg
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.models.observation_model import causal_hrf_convolution
from neurocircuit.synthetic.gated_world import generate_gated
from neurocircuit.synthetic.fc_attribution import profile,attribute


def test_spectral_noise_calibration_is_blind_to_truth():
    rng=np.random.default_rng(32);B,R,T=24,2,512
    rho=np.array([.6,.75]);q=np.array([.16,.09]);r=np.array([.0025,.01])
    x=np.zeros((B,R,T))
    for t in range(1,T):x[...,t]=rho*x[...,t-1]+q**.5*rng.standard_normal((B,R))
    # BOLD HRFs attenuate high-frequency power differently by parcel.
    h=np.array([[0,.1,.5,.3,.1],[0,.05,.2,.5,.25]])
    y=np.stack([np.stack([np.convolve(a,k)[:T] for a,k in zip(run,h)]) for run in x])
    y+=rng.standard_normal(y.shape)*r[None,:,None]**.5
    cal=calibrate_spectra(y,h)
    np.testing.assert_allclose(cal.observation_var,r,rtol=.35)
    np.testing.assert_allclose(cal.process_var,q,rtol=.35)
    assert cal.observation_var[1]>cal.observation_var[0]


def test_absolute_noise_precision_and_antithetic_mean():
    torch.manual_seed(4)
    m=NeurocircuitMechDecomp(2,attention_mode="persistent_kernel",input_coupling="identity",
        lag_embedding_mode="seconds",max_lag_seconds=6.,ssm_parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",include_systemic_observation=False).double()
    rt=torch.tensor([[False,True],[False,False]])
    dm=torch.zeros_like(rt);m.initialize_routing_(rt)
    y=torch.randn(1,2,12,dtype=torch.float64);h=torch.tensor([[0.,.5,.5],[0.,.2,.8]],dtype=y.dtype)
    q=torch.tensor([.3,.08],dtype=y.dtype);r=torch.tensor([.04,.1],dtype=y.dtype)
    out=infer_joint_cg(m,y,rt,hrf_kernel=h,tr_seconds=1.,dynamics_mask=dm,
        process_var=q,observation_var=r,l2_weight=.001,n_steps=100,tol=1e-8,
        posterior_draws=3,antithetic=True)
    assert out["history"][-1]["converged"] and all(a["converged"] for a in out["posterior_history"])
    torch.testing.assert_close(out["posterior_samples"].mean(0),out["x_hat"])
    x=out["x_hat"].detach().requires_grad_(True)
    routed=m.route_latent(x,rt,tr_seconds=1.)["drive"]
    pred=m.ssm.transition_prediction(x,u=routed,tr_seconds=1.,dynamics_mask=dm)
    # Likelihood precision uses actual per-sample Q/R, not mean-loss normalization.
    v=((causal_hrf_convolution(x,h)-y).square()/r[None,:,None]).sum()+((x[...,1:]-pred).square()/q[None,:,None]).sum()+.001/r.median()*x.square().sum()
    assert torch.autograd.grad(v,x)[0].abs().max()<2e-6


def test_shift_preserves_gain_and_never_wraps():
    h=np.array([[0.,1.,2.,0.,0.],[0.,0.,1.,2.,0.]])
    shifted=shift_hrf(h,[1.,-1.],1.)
    np.testing.assert_allclose(shifted,[[0,0,1,2,0],[0,1,2,0,0]])
    np.testing.assert_allclose(np.abs(shifted).sum(-1),np.abs(h).sum(-1))
    q,r=bounded_variances(torch.tensor([1e-10,300.]),torch.tensor([.02,3.]),torch.ones(2))
    torch.testing.assert_close(q,torch.tensor([1e-5,100.]))
    torch.testing.assert_close(r,torch.tensor([.02,2.]))


def test_measurement_only_manipulation_is_hemodynamic_fc_block():
    a=generate_gated("baseline",seed=2,runs=3,frames=64,heterogeneous_observation=True)
    b=generate_gated("measurement",seed=2,runs=3,frames=64,heterogeneous_observation=True)
    np.testing.assert_allclose(a.x,b.x)
    result=attribute(profile(a),profile(b),runs=2,frames=128,seed=9)
    assert abs(result["delta_fc"])>.001
    for k,v in result["components"].items():
        np.testing.assert_allclose(v,result["delta_fc"] if k=="hemodynamics" else 0,atol=1e-12)


def test_hrf_ensemble_invalid_donor_not_imputed():
    from neurocircuit.scripts.benchmark_hrf_sensitivity import perturbations
    base=np.array([[0.,.4,.6],[0.,.3,.7]])
    halves=np.array([[[[0.,.2,.8],[0.,.9,.1]],[[0.,.6,.4],[0.,.1,.9]]]])
    valid=np.array([[True,False]])
    out=np.array(perturbations(base,halves,valid,[0]))
    assert out.shape==(3,2,3)
    np.testing.assert_allclose(out[:,1],np.broadcast_to(base[1],(3,3)))
    np.testing.assert_allclose(np.abs(out).sum(-1),1.)
    np.testing.assert_allclose(out[1:,0].mean(0),base[0])
