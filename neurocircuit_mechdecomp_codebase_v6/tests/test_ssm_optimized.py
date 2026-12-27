import torch

from neurocircuit.models.ssm_head import LinearSSM, exact_zoh_discretize


def test_diagonal_dominant_continuous_A_is_stable_and_graph_masked():
    R = 5
    ssm = LinearSSM(
        R,
        parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",
    )
    mask = torch.zeros(R, R, dtype=torch.bool)
    mask[0, 1] = True  # source 0 -> target 1
    mask[2, 3] = True
    A = ssm.effective_A_continuous(mask)
    eig = torch.linalg.eigvals(A)
    assert eig.real.max().item() < 0
    # A row target, column source.
    assert A[1, 0] != 0
    assert A[0, 1] == 0


def test_fast_and_augmented_discretization_agree():
    A = torch.tensor([[-0.5, 0.1], [0.0, -0.3]], dtype=torch.float64)
    B = torch.tensor([[1.0, 0.0], [0.2, 1.0]], dtype=torch.float64)
    a1, b1 = exact_zoh_discretize(A, B, 0.8, method="solve")
    a2, b2 = exact_zoh_discretize(A, B, 0.8, method="augmented")
    assert torch.allclose(a1, a2, atol=1e-10, rtol=1e-10)
    assert torch.allclose(b1, b2, atol=1e-10, rtol=1e-10)


def test_low_rank_cortical_dynamics_cross_sparse_mask_and_remain_stable():
    R = 8
    nc = 4
    ssm = LinearSSM(
        R,
        parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",
        n_cortical_regions=nc,
        cortical_low_rank_rank=2,
    )
    # No explicit C->C mask edges: low-rank cortical background should still
    # contribute off-diagonal cortex-cortex dynamics.
    mask = torch.zeros(R, R, dtype=torch.bool)
    A = ssm.effective_A_continuous(mask)
    c = A[:nc, :nc].clone()
    c.fill_diagonal_(0)
    assert torch.count_nonzero(c).item() > 0
    # It must not leak into noncortical blocks.
    assert torch.count_nonzero(A[:nc, nc:]).item() == 0
    assert torch.count_nonzero(A[nc:, :nc]).item() == 0
    assert torch.linalg.eigvals(A).real.max().item() < 0


def test_low_rank_cortical_dynamics_receive_gradients():
    ssm = LinearSSM(
        6,
        parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",
        n_cortical_regions=4,
        cortical_low_rank_rank=2,
    )
    A = ssm.effective_A_continuous(torch.zeros(6, 6, dtype=torch.bool))
    loss = A[:4, :4].pow(2).sum()
    loss.backward()
    assert ssm.cortical_U.grad is not None
    assert ssm.cortical_V.grad is not None
    assert ssm.cortical_U.grad.abs().sum().item() > 0
    assert ssm.cortical_V.grad.abs().sum().item() > 0


def test_global_low_rank_block_starts_inert_crosses_mask_and_stays_stable():
    import pytest
    R = 6
    kw = dict(parameterization="continuous", continuous_stability_mode="diagonal_dominant")
    mask = torch.zeros(R, R, dtype=torch.bool)
    mask[0, 1] = True
    torch.manual_seed(0); plain = LinearSSM(R, **kw)
    torch.manual_seed(0); ssm = LinearSSM(R, global_low_rank_rank=2, **kw)
    # Inert at initialization and no RNG draws: shared parameters and A_c are unchanged.
    for k, v in plain.state_dict().items():
        assert torch.equal(v, ssm.state_dict()[k])
    assert torch.equal(plain.effective_A_continuous(mask), ssm.effective_A_continuous(mask))
    assert torch.allclose(ssm.global_V[:, 0], torch.full((R,), R ** -0.5))
    with torch.no_grad():
        ssm.global_U.fill_(2.0)  # strong coupling to the shared component
    A = ssm.effective_A_continuous(mask)
    assert A[3, 4] != 0 and not mask[4, 3]  # bypasses the anatomical mask
    assert torch.linalg.eigvals(A).real.max().item() < 0
    ssm.effective_A_continuous(mask).sum().backward()
    assert ssm.global_U.grad.abs().sum() > 0 and ssm.global_V.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        LinearSSM(R, parameterization="continuous", continuous_stability_mode="projected",
                  global_low_rank_rank=1)


def test_observation_reliability_shrinks_previous_frame():
    R, T = 4, 7
    kw = dict(parameterization="continuous", continuous_stability_mode="diagonal_dominant")
    assert LinearSSM(R, **kw).reliability() is None
    assert "reliability_raw" not in dict(LinearSSM(R, **kw).named_parameters())
    ssm = LinearSSM(R, observation_reliability=True, **kw)
    r = ssm.reliability()
    assert torch.allclose(r, torch.full((R,), torch.sigmoid(torch.tensor(2.0)).item()))
    x = torch.randn(1, R, T)
    A_d, _ = ssm.step_matrices(1.5)
    expected = ((x[:, :, :-1] * r[None, :, None]).transpose(1, 2) @ A_d.T).transpose(1, 2)
    pred = ssm.transition_prediction(x, u=None, tr_seconds=1.5)
    assert torch.allclose(pred, expected, atol=1e-6)
    pred.sum().backward()
    assert ssm.reliability_raw.grad.abs().sum() > 0


def test_initialize_self_decay_matches_target_rates():
    import pytest
    R = 6
    mask = torch.zeros(R, R, dtype=torch.bool)
    mask[0, 1] = mask[2, 1] = mask[3, 1] = mask[4, 5] = True   # region 1 has in-degree 3
    rates = torch.tensor([0.3, 0.3, 0.5, 1.0, 2.0, 0.4])
    for frac in (0.0, 0.5):
        torch.manual_seed(0)
        ssm = LinearSSM(R, parameterization="continuous", continuous_stability_mode="diagonal_dominant")
        ssm.initialize_self_decay_(rates, mask, coupling_fraction=frac)
        A = ssm.effective_A_continuous(mask)
        assert torch.allclose(-torch.diagonal(A), rates, atol=1e-5)
        coupling = (A - torch.diag(torch.diagonal(A))).abs().sum(1)
        expected = frac * rates * (mask.sum(0) > 0)        # only regions with sources keep couplings
        assert torch.allclose(coupling, expected, atol=1e-5)
        assert torch.linalg.eigvals(A).real.max().item() < 0
    with pytest.raises(ValueError):
        ssm.initialize_self_decay_(-rates, mask)
