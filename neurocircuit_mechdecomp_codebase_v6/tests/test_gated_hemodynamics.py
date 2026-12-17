import numpy as np
import pytest
import torch

from neurocircuit.inference.coupled_map import infer_latent_states_coupled
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.models.observation_model import HemodynamicObservationModel
from neurocircuit.scripts.benchmark_gated_hemodynamics import fit_condition, paired_changes
from neurocircuit.synthetic.gated_world import N, TRIPLET, generate_gated


def test_gated_world_paired_and_observation_matches_model():
    kw=dict(seed=11,runs=3,frames=48,tr=1.,observation_sd=0.)
    base=generate_gated(**kw)
    for condition in ("null","scale_alias","vascular"):
        w=generate_gated(condition,**kw)
        np.testing.assert_array_equal(base.x,w.x)
        np.testing.assert_array_equal(base.C,w.C)
        assert base.beta==w.beta
        if condition=="vascular":
            assert not np.array_equal(base.y,w.y)
        else:
            np.testing.assert_array_equal(base.y,w.y)
        f=lambda a:torch.tensor(a,dtype=torch.float64)
        obs=HemodynamicObservationModel()(f(w.x),hrf_kernel=f(w.hrf),tr_seconds=w.tr,
            systemic_waveform=f(w.systemic),vascular_delay_seconds=f(w.delay),
            vascular_amplitude=f(w.amplitude))
        np.testing.assert_allclose(obs["y_hat"].numpy(),w.y,rtol=1e-10,atol=1e-10)
    changed=generate_gated("gating",**kw)
    np.testing.assert_array_equal(base.C,changed.C)
    np.testing.assert_array_equal(base.A,changed.A)
    np.testing.assert_array_equal(base.x[:,[0,1,3]],changed.x[:,[0,1,3]])
    assert changed.beta>base.beta
    assert not np.array_equal(base.x[:,2],changed.x[:,2])


def test_coupled_inference_freezes_parameters_and_retains_best():
    w=generate_gated(runs=3,frames=48)
    model=NeurocircuitMechDecomp(N,attention_mode="persistent_kernel",
        lag_embedding_mode="seconds",max_lag_seconds=6.,ssm_parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",input_coupling="identity",
        include_systemic_observation=True,modulator_triplets=[TRIPLET])
    rt,dm=torch.tensor(w.route),torch.tensor(w.dynamics)
    model.initialize_routing_(rt)
    with torch.no_grad():
        model.transformer.persistent.modulation.beta.fill_(.8)
    before=[p.detach().clone() for p in model.parameters()]
    flags=[p.requires_grad for p in model.parameters()]
    model.train()
    f=lambda a:torch.tensor(a,dtype=torch.float32)
    out=infer_latent_states_coupled(model,f(w.y),rt,tr_seconds=w.tr,hrf_kernel=f(w.hrf),
                  systemic_waveform=f(w.systemic),vascular_delay_seconds=f(w.delay),
                  vascular_amplitude=f(w.amplitude),dynamics_mask=dm,n_steps=5)
    assert out["x_hat"].shape==w.y.shape
    assert out["best_objective"]<=out["history"][0]["loss"]+1e-8
    assert model.training
    assert [p.requires_grad for p in model.parameters()]==flags
    for p,ref in zip(model.parameters(),before):
        torch.testing.assert_close(p,ref,rtol=0,atol=0)
        assert p.grad is None


@pytest.mark.parametrize("mode,estimator",[("oracle","coupled"),("known","alternating"),("misspecified","coupled"),("regional_misspecified","alternating")])
def test_joint_gate_benchmark_smoke(mode,estimator):
    w=generate_gated(runs=3,frames=48,tr=2.)
    row,arr=fit_condition(w,mode=mode,estimator=estimator,
                           n_train=2,steps=2,refresh=1,map_steps=2)
    assert row["beta_true"]==.8
    assert arr["x_hat"].shape==(1,N,48)
    assert arr["gate_hat"].shape==arr["gate_true"].shape
    assert np.isfinite(row["bold_reconstruction_mse"])
    if mode=="oracle":
        np.testing.assert_allclose(arr["x_hat"],arr["x_true"],atol=1e-7)
    else:
        assert not np.allclose(arr["x_hat"],arr["x_true"])
    if mode in ("misspecified","regional_misspecified"):
        assert not np.array_equal(arr["hrf_true"],arr["hrf_supplied"])
    contrast=paired_changes([row,dict(row,scenario="gating",beta_true=1.4,beta_hat=row["beta_hat"]+.1)])
    assert contrast[0]["true_change"]==pytest.approx(.6)
    assert contrast[0]["estimated_change"]==pytest.approx(.1)


def test_modulator_drive_intervention_and_competing_triplets():
    base=generate_gated(seed=4,runs=3,frames=48)
    w=generate_gated("modulator",seed=4,runs=3,frames=48)
    np.testing.assert_array_equal(w.C,base.C)
    np.testing.assert_array_equal(w.A,base.A)
    assert w.beta==base.beta
    np.testing.assert_allclose(w.x[:,3],base.x[:,3]*.5)
    np.testing.assert_array_equal(w.x[:,[0,1]],base.x[:,[0,1]])
    row,arr=fit_condition(w,mode="oracle",triplet_set="competing",
                          n_train=2,steps=2,refresh=1,map_steps=2)
    assert arr["betas_hat"].shape==(3,)
    assert row["decoy_beta_absmax"]==pytest.approx(np.abs(arr["betas_hat"][1:]).max())
