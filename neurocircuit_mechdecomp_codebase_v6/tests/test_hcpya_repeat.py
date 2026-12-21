import csv
from pathlib import Path
import numpy as np
import pytest
nib = pytest.importorskip('nibabel')
from neurocircuit.scripts.hcpya_manifest import inventory,complete,write_tsv,read_manifest,RUNS
from neurocircuit.scripts.prepare_hcpya import extract_pair
from neurocircuit.scripts.benchmark_hcpya_repeat import fingerprints,icc_absolute
from neurocircuit.scripts.benchmark_empirical import atlas_spec,make_model


def test_manifest_complete_one_source(tmp_path):
    q,fix,local=(tmp_path/p for p in ("q","fix","local"))
    sid="999999"
    for run in RUNS:
        f=fix/sid/"fixextended"/sid/"MNINonLinear"/"Results"/run/f"{run}_hp2000_clean.nii.gz"
        c=q/sid/"fix_rapidtide"/run/f"{run}_hp2000_clean_rapidtide.nii.gz"
        for p in (f,c):
            p.parent.mkdir(parents=True,exist_ok=True);p.touch()
    local.mkdir()
    rows=inventory(q,fix,local)
    a=complete(rows,"qunex_fix_rapidtide")
    assert len(a)==1 and not complete(rows,"local_fix_slfo")
    manifest=tmp_path/"manifest.tsv"
    write_tsv(manifest,a[sid]);assert len(read_manifest(manifest))==4
    Path(a[sid][0]["cleaned"]).unlink()
    assert not complete(inventory(q,fix,local),"qunex_fix_rapidtide")


def test_matched_extraction_and_grid_failure(tmp_path):
    a=np.zeros((3,3,3),np.int16)
    a[0,:,:]=1;a[1,:,:]=2
    rng=np.random.default_rng(1);x=rng.normal(size=(*a.shape,60)).astype(np.float32)
    y=x*.8
    aff=np.diag([2.,2.,2.,1.])
    ap=tmp_path/"a.nii.gz";nib.save(nib.Nifti1Image(a,aff),ap)
    def save(name,arr,aff):
        img=nib.Nifti1Image(arr,aff);img.header.set_zooms((2,2,2,.72));img.header.set_xyzt_units("mm","sec")
        p=tmp_path/name;nib.save(img,p);return p
    f=save("f.nii.gz",x,aff);c=save("c.nii.gz",y,aff)
    xp,yp,qc,_=extract_pair(f,c,ap,[1,2],expected_frames=60,trim=20)
    assert xp.shape==(2,40) and np.allclose(yp,xp*.8,atol=1e-7)
    assert all(r["coverage"]==1 for r in qc)
    y[0,:,:,:]=0
    bad=save("bad.nii.gz",y,aff)
    with pytest.raises(ValueError,match="coverage"):
        extract_pair(f,bad,ap,[1,2],expected_frames=60,trim=20)
    shifted=aff.copy();shifted[0,3]=2
    bad=save("shifted.nii.gz",x,shifted)
    with pytest.raises(ValueError,match="exact atlas grid"):
        extract_pair(f,bad,ap,[1,2],expected_frames=60,trim=20)


def test_repeat_metric_and_atlas():
    x=np.random.default_rng(0).normal(size=(5,12))
    stats=fingerprints(x,x)
    assert stats["identification_accuracy"]==1
    assert np.allclose(icc_absolute(x,x),1)
    assert np.isnan(icc_absolute(x[:2],x[:2])).all()
    rois,(route,dyn)=atlas_spec("cbgtc_v1")
    assert len(rois)==164 and route.shape==dyn.shape==(164,164)
    model=make_model("persistent",0,164)
    assert model.transformer.persistent.coefficients.shape[:2]==(164,164)


def test_tom_manifest_censor_windows(tmp_path):
    from neurocircuit.scripts.hcpya_tom_manifest import inventory, read_censor, longest_span
    root,afni=tmp_path/"clean",tmp_path/"afni"
    sid="999998"
    for run in RUNS:
        short=run.removeprefix("rfMRI_")
        dst=root/short;dst.mkdir(parents=True)
        (dst/f"rapidtide_{sid}_{short}_desc-lfofilterCleaned_bold.nii.gz").touch()
        src=afni/short;src.mkdir(parents=True)
        valid=np.ones(1200,int);valid[480:500]=0
        np.savetxt(src/f"motion_{sid}_censor.1D",valid,fmt="%d")
    rows=inventory(root,afni,400)
    assert len(rows)==4 and all(r["status"]=="eligible" for r in rows)
    assert all((r["span_start"],r["span_stop"],r["span_frames"])==(500,1200,700) for r in rows)
    assert longest_span([1,0,1,0,1],trim=0)==(0,1)
    bad=Path(rows[0]["censor"])
    bad.write_text("1 2 0\n")
    with pytest.raises(ValueError): read_censor(bad)
    assert sum(r["status"]=="invalid_censor" for r in inventory(root,afni))==1
    bad.unlink()
    assert sum(r["status"]=="missing_censor" for r in inventory(root,afni))==1


def test_tom_extract_contiguous_window_without_precompanion(tmp_path):
    a=np.zeros((3,3,3),np.int16);a[0]=1;a[1]=2
    aff=np.diag([2.,2.,2.,1.])
    ap=tmp_path/"atlas.nii.gz";nib.save(nib.Nifti1Image(a,aff),ap)
    x=np.random.default_rng(3).normal(size=(3,3,3,60)).astype(np.float32)
    x[...,25:30]=0  # rejected interval, not included during extraction
    img=nib.Nifti1Image(x,aff);img.header.set_zooms((2,2,2,.72));img.header.set_xyzt_units("mm","sec")
    f=tmp_path/"clean.nii.gz";nib.save(img,f)
    xp,yp,qc,_=extract_pair(None,f,ap,[1,2],expected_frames=60,trim=30,stop=52)
    assert xp.shape==yp.shape==(2,22)
    assert np.allclose(yp[0],x[0,...,30:52].reshape(-1,22).mean(0),atol=1e-7)
    assert np.array_equal(xp,yp)


def test_tom_prepare_manifest_and_window_validation(tmp_path,monkeypatch):
    import neurocircuit.scripts.prepare_hcpya as prep
    from neurocircuit.atlas.cbgtc_v1 import canonical_roi_ids
    from neurocircuit.data.public import load_run
    from neurocircuit.scripts.hcpya_tom_manifest import SOURCE
    from neurocircuit.scripts.benchmark_hcpya_repeat import manifest_paths
    a=np.zeros(600,np.int16)
    a[:164*3]=np.repeat(np.arange(1,165),3)
    a=a.reshape(10,10,6)
    aff=np.diag([2.,2.,2.,1.])
    ap=tmp_path/"atlas.nii.gz";nib.save(nib.Nifti1Image(a,aff),ap)
    x=np.random.default_rng(3).normal(size=(*a.shape,1200)).astype(np.float32)
    img=nib.Nifti1Image(x,aff);img.header.set_zooms((2,2,2,.72));img.header.set_xyzt_units("mm","sec")
    f=tmp_path/"clean.nii.gz";nib.save(img,f)
    censor=tmp_path/"censor.1D"
    valid=np.ones(1200,int);valid[500:510]=0
    np.savetxt(censor,valid,fmt="%d")
    def fake_hrf(rec,out,**kwargs):
        out.mkdir(parents=True);p=out/"hrf.npz"
        np.savez_compressed(p,event_number=np.ones(164)*5)
        assert rec.timeseries.shape==(164,690)
        return p
    monkeypatch.setattr(prep,"estimate_rshrf",fake_hrf)
    rows=[dict(subject_id="999998",run_id=r,session=r.split("_")[1],cleaned_source=SOURCE,
               cleaned=str(f),pre_rapidtide="",censor=str(censor),span_start=510,span_stop=1200,
               span_frames=690,minimum_span_frames=400) for r in RUNS]
    for r in rows:prep.prepare(r,ap,tmp_path/"prepared")
    manifest=tmp_path/"manifest.tsv";write_tsv(manifest,rows)
    paths=manifest_paths(manifest,tmp_path/"prepared")
    rec=load_run(paths[0])
    assert rec.roi_ids==canonical_roi_ids() and rec.metadata["window_start"]==510
    assert rec.metadata["motion_censoring"] and not rec.metadata["paired_pre_rapidtide"]
    assert rec.timeseries.shape==(164,690)


def test_tom_root_level_rest1_lr_fallback(tmp_path):
    from neurocircuit.scripts.hcpya_tom_manifest import inventory
    root,afni=tmp_path/"clean",tmp_path/"afni"
    sid="999997";afni.mkdir()
    # Historical REST1_LR layout differs from the other three acquisitions.
    (afni/f"{sid}_Clean_rfMRI_REST1_LR.nii.gz").touch()
    np.savetxt(afni/f"motion_{sid}_censor.1D",np.ones(1200,int),fmt="%d")
    for run in RUNS:
        short=run.removeprefix("rfMRI_")
        dst=root/short;dst.mkdir(parents=True)
        (dst/f"rapidtide_{sid}_{short}_desc-lfofilterCleaned_bold.nii.gz").touch()
        if short in ("REST1_RL","REST2_LR"):
            src=afni/short;src.mkdir()
            np.savetxt(src/f"motion_{sid}_censor.1D",np.ones(1200,int),fmt="%d")
    rows={r["run_id"]:r for r in inventory(root,afni)}
    assert rows["rfMRI_REST1_LR"]["status"]=="eligible"
    assert rows["rfMRI_REST1_LR"]["pre_rapidtide"]==str(afni/f"{sid}_Clean_rfMRI_REST1_LR.nii.gz")
    assert rows["rfMRI_REST1_LR"]["censor"]==str(afni/f"motion_{sid}_censor.1D")
    # A different run must not accidentally use an ambiguous root-level vector.
    assert rows["rfMRI_REST2_RL"]["status"]=="missing_censor"
    # An explicit REST1_LR censor takes precedence if it exists.
    (afni/"REST1_LR").mkdir()
    v=np.ones(1200,int);v[100]=0
    nested=afni/"REST1_LR"/f"motion_{sid}_censor.1D"
    np.savetxt(nested,v,fmt="%d")
    found=inventory(root,afni)[0]
    assert found["censor"]==str(nested)
    assert found["span_start"]==101


def test_precleaned_environment_does_not_check_rapidtide(monkeypatch):
    import sys
    import neurocircuit.scripts.check_environment as env
    seen=[]
    monkeypatch.setattr(env,"check_model",lambda:None)
    monkeypatch.setattr(env,"_check_cli",lambda name:seen.append(name))
    monkeypatch.setattr(sys,"argv",["check_environment","--profile","precleaned"])
    assert env.main()==0 and seen==["rshrf"]


def test_group_cli_passes_preconditioner(monkeypatch, tmp_path):
    import sys
    from neurocircuit.scripts import benchmark_hcpya_repeat as script
    calls = []
    monkeypatch.setattr(script, "manifest_paths", lambda *a: [])
    monkeypatch.setattr(script, "fit", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["hcpya_repeat", "group", "--manifest", "smoke.tsv",
        "--prepared", str(tmp_path), "--out-dir", str(tmp_path/"out"), "--mode", "neural",
        "--preconditioner", "temporal_block", "--map-steps", "20"])
    script.main()
    assert calls[0]["preconditioner"] == "temporal_block"
    assert calls[0]["estimator"] == "joint_calibrated"
    assert calls[0]["map_steps"] == 20


def test_independent_control_disables_all_cross_region_terms():
    import torch
    from neurocircuit.scripts.benchmark_empirical import verify_circuit_mode
    from neurocircuit.training.losses import latent_dynamics_loss
    torch.set_num_threads(1)
    rois,(rm,dm)=atlas_spec("cbgtc_v1","independent")
    route,dyn=map(torch.tensor,(rm,dm))
    assert not route.any() and not dyn.any()
    model=make_model("persistent",0,len(rois),"independent")
    full=make_model("persistent",0,len(rois))
    torch.testing.assert_close(model.ssm.decay_raw,full.ssm.decay_raw)
    model.initialize_routing_(route)
    verify_circuit_mode(model,route,dyn,"independent")
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    x=torch.randn(1,len(rois),24)
    loss=latent_dynamics_loss(model,x,route,tr_seconds=.72,dynamics_mask=dyn,
                              max_lag_seconds=6.,burn_in=9)
    loss.backward();opt.step();model.project_routing_()
    verify_circuit_mode(model,route,dyn,"independent")
    p=model.transformer.persistent
    assert torch.count_nonzero(p.effective_kernel(route,p.anchor_lag_seconds))==0
