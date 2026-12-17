import numpy as np
import torch
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.models.persistent_lag import PersistentLagKernel
from neurocircuit.models.transformer_head import lagged_windows
from neurocircuit.scripts.benchmark_mechanisms import fit_condition
from neurocircuit.scripts.benchmark_routing_stages import fit_stage
from neurocircuit.synthetic.mechanism_world import generate
from neurocircuit.training.losses import latent_dynamics_loss


def make_model():
    return NeurocircuitMechDecomp(4,lag_embedding_mode="seconds",max_lag_seconds=6.,
        attention_mode="persistent_kernel",input_coupling="identity",
        ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
        include_systemic_observation=False)


def test_grid_interpolation_and_gain_conservation():
    head=PersistentLagKernel(4,6.)
    mask=torch.zeros(4,4,dtype=torch.bool)
    mask[0,2]=mask[1,2]=mask[2,3]=True
    head.initialize_(mask)
    C=head.effective_kernel(mask,torch.arange(7,dtype=torch.float32))
    torch.testing.assert_close(C.sum((0,2)),torch.tensor([0.,0.,.1,.1]))
    torch.testing.assert_close(C,head.coefficients)
    with torch.no_grad():
        head.coefficients.zero_()
        head.coefficients[0,2,3]=.3
        head.coefficients[1,2,6]=.2
        head.coefficients[3,2,1]=999. # prohibited anatomical edge
    g=torch.arange(0.,7.,2.)
    C=head.effective_kernel(mask,g)
    torch.testing.assert_close(C[0,2],torch.tensor([0.,.15,.15,0.]))
    torch.testing.assert_close(C[1,2],torch.tensor([0.,0.,0.,.2]))
    assert torch.count_nonzero(C[~mask])==0
    for dt in (.72,1.,1.5,2.,10.):
        grid=torch.arange(int(6./dt)+1)*dt
        v=head.effective_kernel(mask,grid)
        torch.testing.assert_close(v.sum((0,2)),torch.tensor([0.,0.,.5,0.]))


def test_identity_coupling_drive_causality_and_projected_gradient():
    m=make_model()
    mask=torch.zeros(4,4,dtype=torch.bool)
    mask[0,2]=mask[1,2]=mask[2,3]=True
    m.initialize_routing_(mask)
    x=torch.randn(2,4,24)
    r=m.route_latent(x,mask,tr_seconds=1.,return_pi=True)
    torch.testing.assert_close(m.ssm.input_matrix(),torch.eye(4))
    reconstructed=torch.einsum("btjil,bitl->bjt",r["pi"],lagged_windows(x,7))
    torch.testing.assert_close(reconstructed*r["target_effective_gain"][None,:,None],r["drive"])
    torch.testing.assert_close(r["edge_drive_mean"].sum(1),r["drive"].mean(-1))
    perturbed=x.clone()
    perturbed[...,12:]+=50.
    other=m.route_latent(perturbed,mask,tr_seconds=1.)
    torch.testing.assert_close(other["drive"][...,:12],r["drive"][...,:12])
    loss=latent_dynamics_loss(m,x,mask,tr_seconds=1.,burn_in=6)
    loss.backward()
    coeff=m.transformer.persistent.coefficients
    assert coeff.grad is not None and torch.isfinite(coeff.grad).all()
    assert coeff.grad.abs().sum()>0
    with torch.no_grad():
        coeff[0,2,0]=-1.
    m.project_routing_()
    assert coeff.min()>=0.


def test_integrated_model_matches_sample_grid_joint_fit_and_infers_bold():
    torch.set_num_threads(1)
    w=generate(seed=0,runs=3,frames=48,tr=1.)
    a,arr=fit_condition(w,arch="persistent",mode="oracle",seed=0,n_train=2,
        steps=2,refresh=1,map_steps=2,outer_steps=2,lr=.003,dynamics_weight=.02)
    b,diag=fit_stage(w,stage="static_joint",seed=0,n_train=2,steps=2,lr=.003)
    np.testing.assert_allclose(arr["effective_hat"],diag["effective_hat"],atol=1e-5,rtol=1e-4)
    np.testing.assert_allclose(arr["A_hat"],diag["A_hat"],atol=1e-5,rtol=1e-4)
    assert abs(a["true_history_transition_mse"]-b["test_transition_mse"])<1e-5
    for mode in ("known","misspecified"):
        r,arr=fit_condition(w,arch="persistent",mode=mode,seed=0,n_train=2,
            steps=2,refresh=1,map_steps=2,outer_steps=2,lr=.003,dynamics_weight=.02)
        assert np.isfinite(r["true_history_transition_mse"])
        assert r["off_mask_effective_fraction"]==0.
        assert arr["x_hat"].shape==w.x[2:].shape
