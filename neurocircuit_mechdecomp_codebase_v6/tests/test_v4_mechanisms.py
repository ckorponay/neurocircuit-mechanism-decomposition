import torch
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.models.temporal_encoder import TemporalEncoder
from neurocircuit.training.losses import latent_dynamics_loss


def model_and_mask():
    torch.manual_seed(18)
    m = NeurocircuitMechDecomp(
        4,d_model=8,lag_interaction_dim=4,lag_embedding_mode="seconds",
        max_lag_seconds=2.,attention_mode="edge_conditioned_sparse",
        legacy_oldest_first=False,ssm_parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",
        input_coupling="diagonal",temporal_kernel_size=5,
        include_systemic_observation=False)
    mask = torch.zeros(4,4,dtype=torch.bool)
    mask[0,2] = mask[1,2] = mask[2,3] = True
    return m,mask


def test_v4_causal_encoder():
    enc=TemporalEncoder(8,4,causal=True)
    x=torch.randn(2,3,10)
    y=x.clone()
    y[...,6:]+=100
    assert enc(x).shape==(2,3,10,8)
    torch.testing.assert_close(enc(x)[...,:6,:],enc(y)[...,:6,:])


def test_v4_preserves_direct_target_and_drive_accounting():
    m,mask=model_and_mask()
    A,B=m.ssm.continuous_matrices(mask)
    assert torch.count_nonzero(B-torch.diag(B.diag()))==0
    assert (B.diag()>0).all()
    x=torch.randn(2,4,16)
    out=m.route_latent(x,mask,tr_seconds=1.,return_pi=True)
    assert torch.count_nonzero(out["edge_mass"][:,~mask])==0
    torch.testing.assert_close(out["edge_drive_mean"].sum(dim=1),out["drive"].mean(dim=-1))
    assert torch.count_nonzero(out["drive"][:,:2])==0
    assert torch.all(out["edge_drive_rms"]>=0)
    # Propagation in B_d may be off diagonal; direct B_c must not be.


def test_v4_causal_routing_and_rollout():
    m,mask=model_and_mask()
    m.eval()
    x=torch.randn(1,4,14)
    y=x.clone()
    y[...,8:]+=10
    u=m.route_latent(x,mask,tr_seconds=1.)["drive"]
    v=m.route_latent(y,mask,tr_seconds=1.)["drive"]
    torch.testing.assert_close(u[...,:8],v[...,:8])
    pred=m.rollout(x[...,:8],mask,steps=3,tr_seconds=1.)
    A,B=m.dynamics_matrices(tr_seconds=1.,dynamics_mask=mask)
    torch.testing.assert_close(pred[...,0],x[...,7]@A.T+u[...,7]@B.T)
    assert pred.shape==(1,4,3) and torch.isfinite(pred).all()


def test_v4_transition_gradients():
    m,mask=model_and_mask()
    x=torch.randn(1,4,16)
    loss=latent_dynamics_loss(m,x,mask,tr_seconds=1.,burn_in=4)
    loss.backward()
    for param in (m.ssm.gain_raw,m.transformer.temporal_encoder.conv.weight):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum()>0


def test_receiver_pathway_scale_ambiguity():
    # Negative control: identical effective coefficient under inverse rescaling.
    x=torch.randn(2,4,16)
    b=torch.tensor([.5,1.,2.,.25])[None,:,None]
    torch.testing.assert_close(b*x,(2*b)*(.5*x),rtol=0,atol=0)
