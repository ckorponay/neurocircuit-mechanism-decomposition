import numpy as np
from neurocircuit.synthetic.gated_world import generate_gated
from neurocircuit.synthetic.fc_attribution import BLOCKS,profile,attribute,coalitions,shapley


def test_exact_shapley_additive_interaction():
    v=np.array([sum((i+1) for i in range(6) if m&(1<<i))+
                4*((m&3)==3) for m in range(64)])
    np.testing.assert_allclose(shapley(v),[3,4,3,4,5,6],atol=1e-12)
    np.testing.assert_allclose(shapley(v).sum(),v[-1]-v[0])


def test_paired_null_and_lag_attribution():
    a=profile(generate_gated("baseline",seed=2,runs=3,frames=64))
    b=profile(generate_gated("lag",seed=2,runs=3,frames=64))
    for p in coalitions(a,b):
        np.testing.assert_allclose(p.C.sum(-1),a.C.sum(-1))
    out=attribute(a,b,runs=2,frames=128,seed=8)
    assert abs(out["delta_fc"])>.001
    for k,val in out["components"].items():
        np.testing.assert_allclose(val,out["delta_fc"] if k=="lag" else 0,atol=1e-12)
    null=attribute(a,a,runs=2,frames=128,seed=8)
    np.testing.assert_allclose(null["delta_fc"],0,atol=1e-12)
    np.testing.assert_allclose(list(null["components"].values()),0,atol=1e-12)


def test_zero_strength_does_not_create_lag_attribution():
    a=profile(generate_gated("baseline",runs=3,frames=64))
    b=profile(generate_gated("baseline",runs=3,frames=64))
    b.C[0,2]=0
    for p in coalitions(a,b):
        np.testing.assert_allclose(p.C, a.C if p.C[0,2].sum()>0 else b.C)
