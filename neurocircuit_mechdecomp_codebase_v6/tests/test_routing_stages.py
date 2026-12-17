"""Small actual-PyTorch stage checks; run in the NMD environment."""
import numpy as np
import torch

from neurocircuit.models.transformer_head import lagged_windows
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.synthetic.mechanism_world import generate
from neurocircuit.scripts.benchmark_routing_stages import fit_stage


def test_all_routing_stages_smoke():
    torch.set_num_threads(1)
    w=generate(runs=3,frames=48,tr=2.)
    for s in ("nnls_fixed_A","v4_fixed_A","static_fixed_A","static_joint","v4_joint"):
        r,a=fit_stage(w,stage=s,seed=0,n_train=2,steps=2)
        assert np.isfinite(r["test_transition_mse"])
        assert a["effective_hat"].shape==w.effective.shape
        assert r["off_mask_fraction"]==0.
        if s.endswith("fixed_A"):
            np.testing.assert_allclose(a["A_hat"],w.A_c,rtol=1e-6,atol=1e-7)
        else:
            assert np.max(np.linalg.eigvals(a["A_hat"]).real)<0


def test_dense_attention_export_reproduces_actual_drive():
    torch.manual_seed(3)
    w=generate(runs=2,frames=48,tr=2.)
    m=NeurocircuitMechDecomp(8,d_model=12,lag_interaction_dim=4,
        lag_embedding_mode="seconds",max_lag_seconds=6.,
        attention_mode="edge_conditioned_sparse",legacy_oldest_first=False,
        ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
        input_coupling="diagonal",temporal_kernel_size=4)
    x=torch.as_tensor(w.x,dtype=torch.float32)
    mask=torch.as_tensor(w.route_mask)
    r=m.route_latent(x,mask,tr_seconds=2.,return_pi=True)
    history=lagged_windows(x,4)
    reconstructed=torch.einsum("btjil,bitl->bjt",r["pi"],history)
    torch.testing.assert_close(reconstructed,r["drive"],rtol=1e-5,atol=1e-6)
