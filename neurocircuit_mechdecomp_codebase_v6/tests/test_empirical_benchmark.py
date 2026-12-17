import numpy as np
import torch
from neurocircuit.atlas.public150 import rois150, masks150
from neurocircuit.data.public import save_run
from neurocircuit.data.schema import TimeseriesRecord
from neurocircuit.scripts.benchmark_empirical import candidates, fit, _norm

def test_empirical_candidates_and_prefix_normalization():
    tri=candidates();route,_=masks150()
    assert len(tri)==len(set(tri))>0
    assert all(len({k,i,j})==3 and route[i,j] for k,i,j in tri)
    r=rois150()
    assert all(r[j].group=="S" and r[i].group=="C" for k,i,j in tri)
    a=torch.arange(80.).reshape(1,2,40)
    b=a.clone();b[...,20:]+=1000.
    torch.testing.assert_close(_norm(a,20)[...,:20],_norm(b,20)[...,:20])

def test_empirical_persistent_fit_smoke(tmp_path):
    ids=[r.roi_id for r in rois150()]
    paths=[]
    for i in range(3):
        rec=TimeseriesRecord(str(i),"none",f"run{i}","synthetic_smoke",2.,
                             np.random.default_rng(i).normal(size=(150,48)).astype(np.float32),ids)
        p=tmp_path/f"run{i}.npz";save_run(p,rec);paths.append(p)
    torch.set_num_threads(1)
    rows=fit(paths,tmp_path/"out",arch="gated",mode="bold",steps=1,map_steps=1,
             forecast=False,gate_lr=.003)
    assert {r["split"] for r in rows}=={"train","validation","test"}
    assert all(np.isfinite(r["dynamics_mse"]) for r in rows)
    assert (tmp_path/"out"/"gates.csv").is_file()

def test_baseline_radius_projection():
    from neurocircuit.scripts.benchmark_empirical import baseline_companion_radius,project_baseline_radius_
    from neurocircuit.models.model import NeurocircuitMechDecomp
    m=NeurocircuitMechDecomp(3,attention_mode="persistent_kernel",input_coupling="identity",
        ssm_parameterization="continuous",continuous_stability_mode="diagonal_dominant",
        lag_embedding_mode="seconds",max_lag_seconds=6.,include_systemic_observation=False)
    rt=~torch.eye(3,dtype=torch.bool);dm=torch.zeros_like(rt)
    m.initialize_routing_(rt)
    with torch.no_grad():m.transformer.persistent.coefficients.fill_(.4)
    before=baseline_companion_radius(m,rt,dm,2.)
    assert before>1.
    after,scale=project_baseline_radius_(m,rt,dm,2.,.98)
    assert scale<1 and after<=.98001
    assert baseline_companion_radius(m,rt,dm,2.)<=.98001

def test_ridge_uses_identical_prefix_standardization():
    from neurocircuit.scripts.benchmark_empirical_ridge import norm
    x=np.random.default_rng(123).normal(size=(4,48))
    np.testing.assert_allclose(norm(x,24),_norm(torch.tensor(x)[None],24).numpy()[0],
                               rtol=1e-10,atol=1e-10)
