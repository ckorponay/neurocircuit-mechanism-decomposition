import numpy as np
import pytest
import torch
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.models.pathway_modulation import ThirdRegionGate
from neurocircuit.models.transformer_head import lagged_windows
from neurocircuit.inference.gaussian_persistent import fit_gaussian_em


def gated_model():
    return NeurocircuitMechDecomp(4,attention_mode="persistent_kernel",
        lag_embedding_mode="seconds",max_lag_seconds=2.,
        ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
        input_coupling="identity",include_systemic_observation=False,
        modulator_triplets=[(3,0,2)])


def test_modulator_changes_only_selected_edge_before_aggregation():
    m=gated_model()
    route=torch.zeros(4,4,dtype=torch.bool)
    route[0,2]=route[1,2]=True
    m.initialize_routing_(route)
    with torch.no_grad():
        p=m.transformer.persistent
        p.coefficients.zero_()
        p.coefficients[0,2,1]=.3
        p.coefficients[1,2,0]=.2
    x=torch.ones(1,4,8)
    out0=m.route_latent(x,route,tr_seconds=1.)
    torch.testing.assert_close(out0["edge_gate"],torch.ones_like(out0["edge_gate"]))
    with torch.no_grad(): p.modulation.beta.fill_(.9)
    out=m.route_latent(x,route,tr_seconds=1.)
    gate=out["edge_gate"][0,0]
    torch.testing.assert_close(out["drive"][0,2,1:],.3*gate[1:]+.2)
    torch.testing.assert_close(out["edge_drive_mean"].sum(1),out["drive"].mean(-1))
    torch.testing.assert_close(out["edge_drive_mean"][:,1,2],out0["edge_drive_mean"][:,1,2])
    assert (out["drive"][:,3,:]==0).all()
    x2=x.clone(); x2[:,3,4:]=-1.
    altered=m.route_latent(x2,route,tr_seconds=1.)
    torch.testing.assert_close(out["drive"][...,:4],altered["drive"][...,:4])
    assert (out["drive"][:,2,4:]>altered["drive"][:,2,4:]).all()
    out["drive"].square().mean().backward()
    assert p.modulation.beta.grad.abs().sum()>0
    with pytest.raises(ValueError,match="static persistent"):
        fit_gaussian_em(m,np.ones((1,4,9)),np.ones((4,1)),route,route,1.)


def test_invalid_gate_mask_and_triplet():
    with pytest.raises(ValueError):
        ThirdRegionGate(4,[(0,0,2)])
    g=ThirdRegionGate(4,[(3,0,2)])
    with pytest.raises(ValueError,match="allowed"):
        g(torch.ones((1,4,10)),torch.zeros(4,4,dtype=torch.bool))
