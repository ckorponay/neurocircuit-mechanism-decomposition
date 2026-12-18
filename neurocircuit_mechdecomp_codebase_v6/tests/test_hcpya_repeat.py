import csv
from pathlib import Path
import numpy as np
import nibabel as nib
import pytest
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
