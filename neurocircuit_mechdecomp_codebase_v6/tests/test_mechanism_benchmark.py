"""Integration smoke tests for the actual NMD model (requires torch)."""
import numpy as np
import torch
from neurocircuit.synthetic.mechanism_world import generate
from neurocircuit.models.observation_model import HemodynamicObservationModel
from neurocircuit.scripts.benchmark_mechanisms import fit_condition, paired_contrasts


def test_independent_measurement_matches_known_parameters():
    w = generate(runs=2, frames=48, tr=2., observation_noise=0.)
    f = lambda a: torch.as_tensor(a, dtype=torch.float64)
    pred = HemodynamicObservationModel()(f(w.x), hrf_kernel=f(w.hrf),
        tr_seconds=w.tr, systemic_waveform=f(w.systemic),
        vascular_delay_seconds=f(w.delay), vascular_amplitude=f(w.amplitude))
    np.testing.assert_allclose(pred["y_hat"].numpy(), w.y, atol=1e-10)


def test_all_fit_modes_and_direct_input_ablation():
    torch.set_num_threads(1)
    w = generate(runs=3, frames=48, tr=2.)
    for arch, mode in (("v3.5","oracle"), ("diagonal_only","oracle"),
                       ("causal_only","oracle"), ("v4","oracle"),
                       ("v4","known"), ("v4","misspecified")):
        row, arrays = fit_condition(w, arch=arch, mode=mode, seed=2, n_train=2,
            steps=1, refresh=1, map_steps=2, outer_steps=2, lr=.003, dynamics_weight=.02)
        assert np.isfinite(row["true_history_transition_mse"])
        assert arrays["effective_hat"].shape == w.effective.shape
        assert arrays["x_hat"].shape == w.x[2:].shape
        assert row["estimated_target_biological_gain"] is None
        if arch in ("v4", "diagonal_only"):
            assert row["off_mask_effective_fraction"] == 0.
        if mode == "oracle":
            assert row["latent_rmse"] < 1e-6


def test_pairing_does_not_impute_unidentified_factors():
    w = generate(runs=3, frames=48, tr=2.)
    r, _ = fit_condition(w, arch="v4", mode="oracle", seed=3, n_train=2,
        steps=1, refresh=1, map_steps=1, outer_steps=1, lr=.003, dynamics_weight=.02)
    alt = dict(r, scenario="scale_alias", true_target_biological_gain=2*r["true_target_biological_gain"])
    rows = paired_contrasts([r, alt])
    assert all(z["estimated_delta"] is None for z in rows if z["readout"]=="target_biological_gain")
    assert all(z["absolute_delta_error"] == 0 for z in rows if z["readout"]=="source_rms")
