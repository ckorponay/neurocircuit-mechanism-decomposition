import numpy as np
import torch
from neurocircuit.inference.gaussian_persistent import (
    smooth_gaussian, transition_blocks, expected_transition_variance, fit_gaussian_em,
)
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.synthetic.mechanism_world import generate
from neurocircuit.scripts.benchmark_mechanisms import fit_condition


def test_posterior_against_direct_dense_conditioning():
    # Two channels, two lags, asymmetric transition, non-instant HRFs, two runs.
    rng = np.random.default_rng(4)
    n, T, L = 2, 7, 2
    f = np.array([[[.6, .2], [0., .4]], [[0., .1], [.15,0.]]])
    h = np.array([[.1,.7,.2],[.2,.2,.6]])
    q, r, q0 = np.array([.12,.06]), np.array([.025,.03]), np.array([.5,.9])
    y = rng.normal(size=(2,n,T))
    post = smooth_gaussian(y,f,h,q,r,initial_var=q0)
    D = np.eye(T*n)
    H = np.zeros_like(D)
    for t in range(T):
        if t>=L:
            for l in range(L):
                D[t*n:(t+1)*n,(t-1-l)*n:(t-l)*n] = -f[l]
        for k in range(min(t+1,h.shape[1])):
            H[t*n:(t+1)*n,(t-k)*n:(t-k+1)*n] = np.diag(h[:,k])
    v = np.r_[np.tile(q0,L),np.tile(q,T-L)]
    Di = np.linalg.inv(D)
    prior = Di@np.diag(v)@Di.T
    R = np.diag(np.tile(r,T))
    marginal = H@prior@H.T+R
    K = np.linalg.solve(marginal,H@prior).T
    cov = prior-K@H@prior
    means = y.transpose(0,2,1).reshape(2,-1)@K.T
    np.testing.assert_allclose(post.covariance,cov,atol=1e-11)
    np.testing.assert_allclose(post.mean.transpose(0,2,1).reshape(2,-1),means,atol=1e-11)
    residual = y.transpose(0,2,1).reshape(2,-1)-means@H.T
    var = (residual**2+np.diag(H@cov@H.T)).reshape(2,T,n).mean((0,1))
    np.testing.assert_allclose(post.observation_residual_var,var,atol=1e-11)
    # Direct full distribution check of sufficient statistics and likelihood.
    expected = []
    for t in range(L,T):
        i = np.concatenate([np.arange((t-l)*n,(t-l+1)*n) for l in range(L+1)])
        expected.append(cov[np.ix_(i,i)]+means[:,i].T@means[:,i]/2)
    np.testing.assert_allclose(post.transition_moment,np.mean(expected,axis=0),atol=1e-11)
    flat = y.transpose(0,2,1).reshape(2,-1)
    ll = -.5*(2*(T*n*np.log(2*np.pi)+np.linalg.slogdet(marginal)[1])
              +np.sum(flat*np.linalg.solve(marginal,flat.T).T))
    np.testing.assert_allclose(post.log_likelihood,ll,atol=1e-10)
    W = np.concatenate((np.eye(n),-f.transpose(1,0,2).reshape(n,-1)),axis=1)
    np.testing.assert_allclose(expected_transition_variance(torch.tensor(f),
                               torch.tensor(post.transition_moment)).numpy(),
                               np.diag(W@np.mean(expected,axis=0)@W.T),atol=1e-11)


def test_gaussian_em_integrated_smoke_and_monotonic_likelihood():
    torch.set_num_threads(1)
    w = generate(seed=4,runs=3,frames=40,tr=2.)
    row, arrays = fit_condition(w,arch="persistent",mode="known",seed=4,n_train=2,
                  steps=12,refresh=4,map_steps=2,outer_steps=2,lr=.01,
                  dynamics_weight=.02,estimator="gaussian_em")
    ll = arrays["em_log_likelihood"]
    assert np.isfinite(ll).all()
    assert np.all(np.diff(ll)>=-1e-7)
    assert ll[-1]>ll[0]
    assert row["off_mask_effective_fraction"]==0
    assert np.all(arrays["posterior_variance"]>0)
    assert np.all(arrays["process_var_hat"]>0)
    assert np.all(arrays["observation_var_hat"]>0)
    assert row["estimated_source_rms"]>=row["posterior_mean_source_rms"]
    assert arrays["x_hat"].shape==w.x[2:].shape
