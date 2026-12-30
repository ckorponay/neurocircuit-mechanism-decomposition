from dataclasses import replace
import gzip
import json
import numpy as np
import pytest
import torch

from neurocircuit.atlas.public150 import rois150, order150, masks150
from neurocircuit.data.public import save_run,load_run,subject_split,contiguous_window,extract_bids_run
from neurocircuit.data.schema import TimeseriesRecord
from neurocircuit.data.openfmind import combine_run,read_range
from neurocircuit.preprocessing.parcel_hemodynamics import load_rshrf_mat
from neurocircuit.scripts.train_public import fit_public,fit_ridge_var1,RIDGE_GRID


def records():
    ids=[r.roi_id for r in rois150()]
    rng=np.random.default_rng(0)
    return [TimeseriesRecord(str(i),"none","run-rest","test",1.,
        rng.normal(size=(150,40)).astype(np.float32),ids,metadata={"processing":"synthetic"})
        for i in range(4)]


def test_graph_labels_and_paths():
    rois=rois150()
    c=[r.source_label for r in rois[:100]]
    t=[r.source_label for r in rois[100:]]
    assert order150(c[::-1],t[::-1]) == (list(range(99,-1,-1)),list(range(49,-1,-1)))
    with pytest.raises(ValueError):
        order150(c,t[:-1]+["GPi-lh"])
    mask,dyn=masks150()
    ids={r.roi_id:i for i,r in enumerate(rois)}
    assert mask[ids["S_L_PutVA"],ids["GP_L_Ant"]]
    assert mask[ids["Th_L_VAi"],ids["S_R_CauBody"]]
    assert not np.any(np.diag(mask))
    assert np.all(dyn[mask])
    assert not mask[:100,:100].any() and dyn[:100,:100].any()


def test_splits_and_contiguous(tmp_path):
    recs=records()
    recs.append(replace(recs[0],run_id="run-2"))
    splits=subject_split(recs,seed=17)
    assert splits[0]==splits[-1] and set(splits)=={"train","validation","test"}
    valid=np.ones(40,bool);valid[12:18]=False
    r=replace(recs[0],valid_mask=valid)
    assert contiguous_window(r,10,5)==slice(18,28)
    p=save_run(tmp_path/"record.npz",r)
    assert np.array_equal(load_run(p).timeseries,r.timeseries)
    assert np.array_equal(load_run(p).valid_mask,r.valid_mask)


def test_drop_initial_frames():
    """Leading non-steady-state volumes can be excluded without scrubbing."""
    rec=records()[0]
    # Default is unchanged behaviour: the window still starts at frame 0.
    assert contiguous_window(rec,10,5)==slice(0,10)
    assert contiguous_window(rec,10,5,drop_initial=0)==slice(0,10)
    # Dropping leading frames shifts the window start, keeping max_frames length.
    assert contiguous_window(rec,10,5,drop_initial=1)==slice(1,11)
    assert contiguous_window(rec,10,5,drop_initial=5)==slice(5,15)
    # Whole run retained apart from the dropped head when max_frames is 0.
    assert contiguous_window(rec,0,5,drop_initial=3)==slice(3,40)

    # Composes with an existing valid_mask rather than overriding it.
    valid=np.ones(40,bool);valid[12:18]=False
    masked=replace(rec,valid_mask=valid)
    # Longest valid span is 18:40 (22 frames) vs 0:12, so dropping 2 leading
    # frames must not change the chosen segment.
    assert contiguous_window(masked,0,5,drop_initial=2)==slice(18,40)
    # Dropping leading frames can change which span is longest: here 0:30 is the
    # winner normally, but once 25 frames go the later 31:40 span is longer.
    short=replace(rec,valid_mask=np.r_[np.ones(30,bool),np.zeros(1,bool),np.ones(9,bool)])
    assert contiguous_window(short,0,5)==slice(0,30)
    assert contiguous_window(short,0,5,drop_initial=25)==slice(31,40)

    # The caller's mask is never mutated in place.
    before=valid.copy()
    contiguous_window(masked,0,5,drop_initial=4)
    assert np.array_equal(valid,before)

    with pytest.raises(ValueError):
        contiguous_window(rec,10,5,drop_initial=-1)
    with pytest.raises(ValueError):  # nothing left to use
        contiguous_window(rec,10,5,drop_initial=40)
    with pytest.raises(ValueError):  # remaining segment shorter than min_frames
        contiguous_window(rec,10,5,drop_initial=37)


def test_drop_initial_frames_in_fit_public(tmp_path):
    """The flag reaches fit_public, moves the window, and is recorded in config."""
    for i,r in enumerate(records()):
        save_run(tmp_path/"runs"/f"run-{i:05d}.npz",r)
    paths=sorted((tmp_path/"runs").glob("*.npz"))
    # max_frames must stay above fit_public's own 24-frame minimum segment length.
    report=fit_public(paths,tmp_path/"out",mode="bold",epochs=1,max_frames=30,
                      drop_initial_frames=3)
    assert report["config"]["drop_initial_frames"]==3
    assert all(run["window"]==[3,33] for run in report["runs"])

    base=fit_public(paths,tmp_path/"out_base",mode="bold",epochs=1,max_frames=30)
    assert base["config"]["drop_initial_frames"]==0
    assert all(run["window"]==[0,30] for run in base["runs"])

    with pytest.raises(ValueError):
        fit_public(paths,tmp_path/"out_bad",mode="bold",epochs=1,drop_initial_frames=-1)


def test_fmind_nifti_and_order():
    nib=pytest.importorskip("nibabel")
    rois=rois150()
    def dataset(rs):
        a=np.broadcast_to(np.arange(len(rs),dtype=np.float32)[:,None,None,None],(len(rs),1,1,6)).copy()
        return gzip.compress(nib.Nifti1Image(a,np.eye(4)).to_bytes()), {
            "RepetitionTime":.8,"ROILabels":[r.source_label for r in rs]}
    c,cm=dataset(rois[:100][::-1]); t,tm=dataset(rois[100:][::-1])
    rec=combine_run(c,t,cm,tm,dataset="ds1",sub="01",ses="none",key="run")
    assert rec.timeseries.shape==(150,6)
    assert rec.timeseries[0,0]==99 and rec.timeseries[100,0]==49
    with pytest.raises(ValueError):
        combine_run(c,t,cm,{**tm,"NVolumesRemoved":2},dataset="ds1",sub="01",ses="none",key="run")


def test_ranges_fail_closed():
    class Res:
        status_code=200
        headers={}
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def raise_for_status(self): pass
    class Session:
        def get(self,*args,**kwargs):
            assert kwargs["stream"]
            return Res()
    with pytest.raises(RuntimeError):
        read_range({"shard":"test.tar","offset":10,"size":20},"https://example.com",Session())


def test_bids_space_and_coverage(tmp_path):
    nib=pytest.importorskip("nibabel")
    atlas=tmp_path/"atlas_space-MNI152NLin6Asym_dseg.nii.gz"
    labels=np.array([1,2],np.int16).reshape((2,1,1))
    nib.save(nib.Nifti1Image(labels,np.eye(4)),atlas)
    roi=tmp_path/"map.tsv";roi.write_text("roi_id\tlabel\na\t1\nb\t2\n")
    bold=tmp_path/"sub-1_task-rest_space-MNI152NLin6Asym_desc-preproc_bold.nii.gz"
    data=np.arange(24,dtype=np.float32).reshape(2,1,1,12)
    img=nib.Nifti1Image(data,np.eye(4));img.header.set_xyzt_units("mm","sec")
    nib.save(img,bold)
    r=extract_bids_run(bold,atlas,roi,dataset="ds",atlas_space="MNI152NLin6Asym")
    assert np.array_equal(r.timeseries,data.reshape(2,12))
    with pytest.raises(ValueError):
        extract_bids_run(bold,atlas,roi,dataset="ds",atlas_space="MNI152NLin2009cAsym")


def test_rshrf_sampling(tmp_path):
    from scipy.io import savemat
    p=tmp_path/"hrf.mat"
    h=np.tile(np.arange(10)[:,None],(1,2))
    savemat(p,{"para":{"TR":.9,"dt":.3},"hrfa":h,"event_number":[2,3]})
    shape,gain,events=load_rshrf_mat(p,.9,2)
    assert shape.shape==(2,4) and np.allclose(shape[0],np.array([0,3,6,9])/18)
    assert np.allclose(gain,18)
    with pytest.raises(ValueError): load_rshrf_mat(p,1.,2)


def test_training_bold_and_neural(tmp_path):
    torch.set_num_threads(1)
    paths=[save_run(tmp_path/f"run-{i}.npz",r) for i,r in enumerate(records())]
    report=fit_public(paths,tmp_path/"bold",epochs=1,max_frames=30,max_lag_seconds=2,d_model=8,interaction_dim=4)
    assert all("persistence_mse" in row for row in report["runs"])
    assert (tmp_path/"bold"/"model.pt").is_file()
    for i,(p,r) in enumerate(zip(paths,records())):
        r=replace(r,metadata={"processing":"parcel_rapidtide_cleaned"})
        save_run(p,r)
        folder=tmp_path/p.stem/"rshrf";folder.mkdir(parents=True)
        h=np.zeros((150,3),np.float32);h[:,1]=1
        np.savez_compressed(folder/"hrf.npz",hrf_kernel=h,roi_ids=r.roi_ids,
            tr_seconds=r.tr_seconds,run_id=r.run_id,subject_id=r.subject_id,
            dataset=r.dataset,visit_id=r.visit_id,observation="vascular_cleaned")
    report=fit_public(paths,tmp_path/"neural",mode="neural",epochs=1,max_frames=30,
                      max_lag_seconds=2,map_steps=2,outer_steps=1,d_model=8,interaction_dim=4)
    assert all("vascular_cleaned_bold_reconstruction_mse" in row for row in report["runs"])
    assert len(list((tmp_path/"neural").glob("latent-*.npz")))==4


def test_motion_qc_preserves_frame_count():
    pd=pytest.importorskip("pandas")
    from neurocircuit.data.public import motion_qc
    r=records()[0]
    m=np.linspace(-1,1,40)
    x=r.timeseries+3*m
    r=replace(r,timeseries=x.astype(np.float32))
    df=pd.DataFrame({c:m for c in ("trans_x","trans_y","trans_z","rot_x","rot_y","rot_z")})
    df["framewise_displacement"]=np.r_[np.nan,np.zeros(39)]
    out=motion_qc(r,df,regress=True)
    assert out.timeseries.shape==r.timeseries.shape
    assert np.allclose(out.timeseries.mean(1),r.timeseries.mean(1),atol=1e-6)
    assert np.max(np.abs(out.timeseries @ m))<1e-4


def test_fmind_indexed_download(tmp_path,monkeypatch):
    pd=pytest.importorskip("pandas")
    try:
        import pyarrow
    except ImportError:
        pytest.skip("Install the compatible Parquet reader via --public-data")
    nib=pytest.importorskip("nibabel")
    hub=pytest.importorskip("huggingface_hub")
    requests=pytest.importorskip("requests")
    from neurocircuit.data.openfmind import download_runs
    from io import BytesIO
    import types
    rows=[];payloads={};offset=0
    for atlas,rs in [("schaefer100",rois150()[:100]),("tians3",rois150()[100:])]:
        a=np.ones((len(rs),1,1,30),np.float32)
        payload={
            "nii.gz":gzip.compress(nib.Nifti1Image(a,np.eye(4)).to_bytes()),
            "json":json.dumps({"ROILabels":[r.source_label for r in rs],"RepetitionTime":.8}).encode()
        }
        for ext,b in payload.items():
            rows.append(dict(atlas=atlas,task_type="rest",dataset="ds000001",sub="01",ses="none",
                key="ds000001_sub-01_task-rest_atlas-"+atlas,ext=ext,shard="part.tar",offset=offset,size=len(b)))
            payloads[f"bytes={offset}-{offset+len(b)-1}"]=b
            offset+=len(b)
    index=tmp_path/"index.parquet";pd.DataFrame(rows).to_parquet(index)
    class API:
        def dataset_info(self,*a,**k): return types.SimpleNamespace(sha="mocksha")
    class Session:
        headers={}
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def get(self,url,headers,**kw):
            raw=payloads[headers["Range"]]
            class Response:
                status_code=206
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def raise_for_status(self):pass
            response=Response()
            response.headers={"Content-Range":headers["Range"].replace("="," ")+"/"+str(offset)}
            response.raw=BytesIO(raw)
            return response
    monkeypatch.setattr(hub,"HfApi",API)
    monkeypatch.setattr(hub,"get_token",lambda:None)
    monkeypatch.setattr(requests,"Session",Session)
    paths=download_runs(tmp_path/"runs",max_runs=1,index_path=index)
    assert len(paths)==1
    rec=load_run(paths[0])
    assert rec.timeseries.shape==(150,30)
    assert rec.metadata["dataset_revision"]=="mocksha"


def test_fit_public_keeps_best_validation_epoch(tmp_path):
    """The saved model is the epoch with the lowest validation MSE, and scoring the
    validation runs leaves training unchanged."""
    torch.set_num_threads(1)
    recs=records()
    splits=subject_split(recs,seed=0)
    def ar(c,seed):
        e=np.random.default_rng(seed).normal(size=(150,40));x=np.zeros_like(e)
        for t in range(1,40): x[:,t]=c*x[:,t-1]+e[:,t]
        return x.astype(np.float32)
    # Training on white noise pulls the own-lag toward zero, so the strongly
    # autocorrelated held-out runs get worse every epoch.
    paths=[save_run(tmp_path/f"run-{i}.npz",replace(r,timeseries=ar(0. if s=="train" else .95,i)))
           for i,(r,s) in enumerate(zip(recs,splits))]
    kw=dict(epochs=3,lr=3e-3,max_frames=30,max_lag_seconds=2,d_model=8,interaction_dim=4)
    best=fit_public(paths,tmp_path/"best",**kw)
    last=fit_public(paths,tmp_path/"last",select_best_epoch=False,**kw)
    curve=best["validation_mse"]
    held=lambda rep: np.mean([r["dynamics_mse"] for r in rep["runs"] if r["split"]=="validation"])
    assert best["config"]["lr"]==3e-3 and best["config"]["select_best_epoch"]
    assert len(curve)==3 and curve[0]<curve[1]<curve[2] and best["selected_epoch"]==1
    assert held(best)==pytest.approx(curve[0])
    assert torch.load(tmp_path/"best"/"model.pt",weights_only=False)["selected_epoch"]==1
    assert last["validation_mse"] is None and last["selected_epoch"]==3
    assert last["training_loss"]==best["training_loss"]
    assert held(last)==pytest.approx(curve[-1])


def test_ridge_var1_recovers_coupling():
    rng=np.random.default_rng(0)
    R=6;W=np.zeros((R,R));W[np.arange(R-1),np.arange(1,R)]=.7  # region r drives r+1
    def run(T=2000):
        x=np.zeros((R,T))
        for t in range(1,T): x[:,t]=W.T@x[:,t-1]+rng.normal(size=R)
        return x
    fits=fit_ridge_var1([run(),run()],["a","a"],lambdas=(1e-6,1e3))
    assert set(fits)=={"a"}
    assert np.abs(fits["a"][1e-6]-W).max()<.05
    assert np.abs(fits["a"][1e3]).max()<.01  # a heavy ridge shrinks toward zero


def test_fit_public_reports_ridge_var1(tmp_path):
    torch.set_num_threads(1)
    paths=[save_run(tmp_path/f"run-{i}.npz",r) for i,r in enumerate(records())]
    rep=fit_public(paths,tmp_path/"out",epochs=1,max_frames=30,max_lag_seconds=2,d_model=8,interaction_dim=4)
    for name in ("var1","var1_pooled"):
        assert rep["baselines"][name]["lambda"] in RIDGE_GRID
        assert len(rep["baselines"][name]["validation_mse_by_lambda"])==len(RIDGE_GRID)
    # One TR, so the per-TR and pooled fits coincide.
    assert all(r["train_var1_mse"]==r["train_var1_pooled_mse"] for r in rep["runs"])
    test=rep["summary"]["test"];runs=[r for r in rep["runs"] if r["split"]=="test"]
    assert test["n_runs"]==len(runs)
    assert test["var1_mse"]==pytest.approx(np.mean([r["train_var1_mse"] for r in runs]))
    assert test["model_skill_vs_var1_pct"]==pytest.approx(100*(1-test["model_mse"]/test["var1_mse"]))
    assert set(rep["summary"])=={"validation","test"}


def test_within_subcortical_edges(tmp_path):
    torch.set_num_threads(1)
    ids={r.roi_id:i for i,r in enumerate(rois150())}
    route,dyn=masks150();route2,dyn2=masks150(within_subcortical=True)
    assert np.array_equal(route,route2) and np.all(dyn2[dyn]) and (dyn2&~dyn).sum()==642
    assert dyn2[ids["S_L_PutVA"],ids["S_R_CauBody"]] and not dyn[ids["S_L_PutVA"],ids["S_R_CauBody"]]
    assert not dyn2[ids["Th_L_VAi"],ids["GP_L_Ant"]]  # across structures: unchanged
    assert not np.any(np.diag(dyn2))
    paths=[save_run(tmp_path/f"run-{i}.npz",r) for i,r in enumerate(records())]
    kw=dict(epochs=1,max_frames=30,max_lag_seconds=2,d_model=8,interaction_dim=4)
    on=fit_public(paths,tmp_path/"on",**kw)  # default in bold mode
    off=fit_public(paths,tmp_path/"off",within_subcortical_edges=False,**kw)
    assert on["config"]["within_subcortical_edges"] and not off["config"]["within_subcortical_edges"]
    assert np.array_equal(torch.load(tmp_path/"on"/"model.pt",weights_only=False)["dynamics_mask"],dyn2)
    assert np.array_equal(torch.load(tmp_path/"off"/"model.pt",weights_only=False)["dynamics_mask"],dyn)
    with pytest.raises(ValueError,match="public150"):
        fit_public(paths,tmp_path/"bad",atlas="cbgtc_v1",within_subcortical_edges=True,**kw)


def test_global_low_rank_flag(tmp_path):
    torch.set_num_threads(1)
    paths=[save_run(tmp_path/f"run-{i}.npz",r) for i,r in enumerate(records())]
    kw=dict(epochs=1,max_frames=30,max_lag_seconds=2,d_model=8,interaction_dim=4)
    rep=fit_public(paths,tmp_path/"g",global_low_rank_rank=2,**kw)
    state=torch.load(tmp_path/"g"/"model.pt",weights_only=False)["model_state_dict"]
    assert rep["config"]["global_low_rank_rank"]==2 and state["ssm.global_U"].shape==(150,2)
    base=fit_public(paths,tmp_path/"base",**kw)  # default: off, no extra parameters
    assert base["config"]["global_low_rank_rank"]==0
    assert "ssm.global_U" not in torch.load(tmp_path/"base"/"model.pt",weights_only=False)["model_state_dict"]
    with pytest.raises(ValueError):
        fit_public(paths,tmp_path/"bad",global_low_rank_rank=-1,**kw)


def test_bold_mode_uses_whole_runs_by_default(tmp_path):
    torch.set_num_threads(1)
    paths=[save_run(tmp_path/f"run-{i}.npz",r) for i,r in enumerate(records())]
    kw=dict(epochs=1,max_lag_seconds=2,d_model=8,interaction_dim=4)
    rep=fit_public(paths,tmp_path/"full",drop_initial_frames=3,**kw)
    assert rep["config"]["max_frames"]==0 and all(r["window"]==[3,40] for r in rep["runs"])
    short=fit_public(paths,tmp_path/"short",max_frames=30,**kw)
    assert all(r["window"]==[0,30] for r in short["runs"])
    with pytest.raises(ValueError):
        fit_public(paths,tmp_path/"bad",max_frames=-1,**kw)
