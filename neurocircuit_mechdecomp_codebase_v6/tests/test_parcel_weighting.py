"""public150 label build, gray-matter weighted parcels, and learned voxel pooling."""
import numpy as np
import pytest

from neurocircuit.atlas.public150 import rois150
from neurocircuit.preprocessing.rapidtide_adapter import load_roi_label_map
from neurocircuit.scripts.build_public150 import build_labels, write_label_table


def test_public150_label_build_maps_names_and_overlaps(tmp_path):
    rois = rois150()
    rng = np.random.default_rng(0)
    # Source integer labels are shuffled relative to public150 order, so the build has
    # to match by name, never by position.
    sch_codes, tian_codes = rng.permutation(100) + 1, rng.permutation(50) + 1
    sch_names = {int(c): r.source_label for c, r in zip(sch_codes, rois[:100])}
    tian_names = {int(c): r.source_label for c, r in zip(tian_codes, rois[100:])}
    sch = np.zeros((151, 2, 1), np.int32)
    tian = np.zeros_like(sch)
    sch[:100, 0, 0] = sch_codes
    tian[100:150, 0, 0] = tian_codes
    # One voxel claimed by both sources: the subcortical label wins and is counted.
    sch[150, 0, 0], tian[150, 0, 0] = sch_codes[0], tian_codes[0]
    labels, qc = build_labels(sch, sch_names, tian, tian_names)
    assert np.array_equal(labels[:150, 0, 0], np.arange(1, 151))
    assert labels[150, 0, 0] == 101 and not labels[:, 1].any()
    # Counts are source voxels: rois[0] also owned the overwritten voxel.
    assert qc["overwrites"][rois[100].roi_id] == 1 and qc["voxel_counts"][rois[0].roi_id] == 2
    ids, codes = load_roi_label_map(write_label_table(tmp_path))
    assert ids == [r.roi_id for r in rois] and codes.tolist() == list(range(1, 151))
    with pytest.raises(KeyError):
        build_labels(sch, {**sch_names, int(sch_codes[5]): "7Networks_LH_Unknown_1"}, tian, tian_names)
    with pytest.raises(ValueError, match="empty"):
        build_labels(np.where(sch == sch_codes[3], 0, sch), sch_names, tian, tian_names)


def _bids_fixture(tmp_path, space="MNI152NLin2009cAsym"):
    """Three 1 mm voxels with distinct time series: a = voxels 0-1, b = voxel 2."""
    nib = pytest.importorskip("nibabel")
    atlas = tmp_path / f"atlas_space-{space}_dseg.nii.gz"
    nib.save(nib.Nifti1Image(np.array([1, 1, 2], np.int16).reshape(3, 1, 1), np.eye(4)), atlas)
    roi = tmp_path / "map.tsv"
    roi.write_text("roi_id\tlabel\na\t1\nb\t2\n")
    data = np.random.default_rng(1).normal(100, 5, size=(3, 1, 1, 12)).astype(np.float32)
    img = nib.Nifti1Image(data, np.eye(4))
    img.header.set_xyzt_units("mm", "sec")
    bold = tmp_path / f"sub-1_task-rest_space-{space}_desc-preproc_bold.nii.gz"
    nib.save(img, bold)
    return nib, atlas, roi, bold, data.reshape(3, 12)


def test_gray_matter_weighted_parcels(tmp_path):
    from neurocircuit.data.public import extract_bids_run
    nib, atlas, roi, bold, y = _bids_fixture(tmp_path)
    gm = tmp_path / "sub-1_space-MNI152NLin2009cAsym_label-GM_probseg.nii.gz"
    nib.save(nib.Nifti1Image(np.array([.8, .4, 0.], np.float32).reshape(3, 1, 1), np.eye(4)), gm)
    kw = dict(dataset="ds", atlas_space="MNI152NLin2009cAsym")
    plain = extract_bids_run(bold, atlas, roi, **kw)
    assert plain.metadata["parcel_weighting"] == "uniform"
    rec = extract_bids_run(bold, atlas, roi, voxel_weights=gm, weighted_rois=["a"], **kw)
    # Voxel 0 has twice voxel 1's gray matter, so it carries 2/3 of parcel a.
    assert np.allclose(rec.timeseries[0], 2 / 3 * y[0] + 1 / 3 * y[1], atol=1e-4)
    assert np.array_equal(rec.timeseries[1], plain.timeseries[1])  # b stays a plain mean
    assert rec.metadata["parcel_weighting"] == "voxel_map"
    assert rec.metadata["weight_mean"] == [pytest.approx(.6), None]
    assert rec.metadata["weight_effective_fraction"][0] == pytest.approx(1.2**2 / (2 * .8))
    with pytest.raises(ValueError, match="no weight"):  # b's only voxel has no gray matter
        extract_bids_run(bold, atlas, roi, voxel_weights=gm, **kw)
    with pytest.raises(ValueError, match="Unknown"):
        extract_bids_run(bold, atlas, roi, voxel_weights=gm, weighted_rois=["c"], **kw)
    for name in ("sub-1_label-GM_probseg.nii.gz",  # native T1w space: no template entity
                 "sub-1_space-MNI152NLin6Asym_label-GM_probseg.nii.gz"):
        other = tmp_path / name
        other.write_bytes(gm.read_bytes())
        with pytest.raises(ValueError, match="template"):
            extract_bids_run(bold, atlas, roi, voxel_weights=other, weighted_rois=["a"], **kw)


def test_average_onto_grid_is_a_partial_volume_mean():
    nib = pytest.importorskip("nibabel")
    from neurocircuit.data.public import average_onto_grid
    rng = np.random.default_rng(2)
    fine = rng.uniform(size=(4, 2, 2)).astype(np.float32)
    img = nib.Nifti1Image(fine, np.eye(4))
    ijk = np.argwhere(np.ones(fine.shape, bool))
    assert np.allclose(average_onto_grid(img, np.eye(4), ijk), fine[tuple(ijk.T)])
    # 2 mm voxels whose footprints are exact 2x2x2 blocks of the 1 mm map.
    coarse = np.diag([2., 2., 2., 1.])
    coarse[:3, 3] = .5
    out = average_onto_grid(img, coarse, np.array([[0, 0, 0], [1, 0, 0]]))
    assert np.allclose(out, [fine[:2].mean(), fine[2:].mean()], atol=1e-6)
    # Anisotropic, non-integer voxels: footprint 1.5 map voxels along x.
    aniso = np.diag([1.5, 1., 1., 1.])
    aniso[0, 3] = .25  # covers map x in [-0.5, 1.0]: voxel 0 fully, voxel 1 half
    out = average_onto_grid(img, aniso, np.array([[0, 0, 0]]))
    assert out[0] == pytest.approx((fine[0, 0, 0] + .5 * fine[1, 0, 0]) / 1.5, abs=.02)


def test_prepare_public_finds_tissue_maps_and_old_confounds(tmp_path):
    from neurocircuit.scripts.prepare_public import find_confounds, find_probseg
    anat = tmp_path / "sub-01" / "anat"
    func = tmp_path / "sub-01" / "ses-1" / "func"
    anat.mkdir(parents=True)
    func.mkdir(parents=True)
    bold = func / "sub-01_ses-1_task-rest_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"
    for name in ("sub-01_label-GM_probseg.nii.gz",  # native space, never chosen
                 "sub-01_space-MNI152NLin2009cAsym_label-GM_probseg.nii.gz",
                 "sub-01_space-MNI152NLin2009cAsym_label-WM_probseg.nii.gz"):
        (anat / name).touch()
    assert find_probseg(tmp_path, bold, "MNI152NLin2009cAsym").name == \
        "sub-01_space-MNI152NLin2009cAsym_label-GM_probseg.nii.gz"
    # Found from the run's own subject folder, even when given a parent of the derivatives.
    assert find_probseg(tmp_path.parent, bold, "MNI152NLin2009cAsym").parent == anat
    with pytest.raises(ValueError, match="Expected one"):
        find_probseg(tmp_path, bold, "MNI152NLin6Asym")
    (anat / "sub-01_space-MNI152NLin2009cAsym_res-2_label-GM_probseg.nii.gz").touch()
    with pytest.raises(ValueError, match="Expected one"):  # ambiguous resolutions
        find_probseg(tmp_path, bold, "MNI152NLin2009cAsym")
    with pytest.raises(FileNotFoundError):
        find_confounds(bold)
    old = func / "sub-01_ses-1_task-rest_desc-confounds_regressors.tsv"
    old.touch()
    assert find_confounds(bold) == old
    new = func / "sub-01_ses-1_task-rest_desc-confounds_timeseries.tsv"
    new.touch()
    assert find_confounds(bold) == new


def test_extract_bids_run_returns_voxels_that_pool_to_its_parcels(tmp_path):
    from neurocircuit.data.public import extract_bids_run
    nib, atlas, roi, bold, y = _bids_fixture(tmp_path)
    gm = tmp_path / "sub-1_space-MNI152NLin2009cAsym_label-GM_probseg.nii.gz"
    nib.save(nib.Nifti1Image(np.array([.8, .4, 0.], np.float32).reshape(3, 1, 1), np.eye(4)), gm)
    kw = dict(dataset="ds", atlas_space="MNI152NLin2009cAsym", return_voxels=True,
              voxel_features={"gm": gm})
    rec, pv = extract_bids_run(bold, atlas, roi, **kw)
    assert np.array_equal(pv.voxels, y) and pv.parcel.tolist() == [0, 0, 1]
    assert pv.weight.tolist() == [1, 1, 1] and np.allclose(pv.features["gm"], [.8, .4, 0])
    assert np.allclose(pv.parcel_series(), rec.timeseries, atol=1e-4)
    assert {k: pv.metadata[k] for k in ("subject_id", "run_id", "dataset")} == \
        {"subject_id": rec.subject_id, "run_id": rec.run_id, "dataset": "ds"}
    rec, pv = extract_bids_run(bold, atlas, roi, voxel_weights=gm, weighted_rois=["a"], **kw)
    assert np.allclose(pv.weight, [.8, .4, 1])  # b is a plain mean
    assert np.allclose(pv.parcel_series(), rec.timeseries, atol=1e-4)
    other = tmp_path / "sub-1_space-MNI152NLin6Asym_label-GM_probseg.nii.gz"
    other.write_bytes(gm.read_bytes())
    with pytest.raises(ValueError, match="template"):
        extract_bids_run(bold, atlas, roi, **{**kw, "voxel_features": {"gm": other}})


def test_motion_regression_commutes_with_pooling():
    pd = pytest.importorskip("pandas")
    from neurocircuit.data.public import regress_motion
    rng = np.random.default_rng(4)
    vox = rng.normal(100, 2, size=(6, 50))
    w = rng.uniform(.2, 1, 6)
    motion = pd.DataFrame(rng.normal(size=(50, 6)),
                          columns=["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"])
    pool = lambda x: np.stack([w[:3] @ x[:3] / w[:3].sum(), w[3:] @ x[3:] / w[3:].sum()])
    clean = regress_motion(vox, motion).astype(np.float64)
    # Regressing the parcels gives the parcels of the regressed voxels, so a run's
    # voxel companion still pools to its motion-regressed parcels.
    assert np.allclose(regress_motion(pool(vox), motion), pool(clean), atol=1e-3)
    assert np.allclose(clean.mean(1), vox.mean(1), atol=1e-3)


def test_prepare_public_saves_voxels_that_pool_to_motion_regressed_parcels(tmp_path, monkeypatch):
    nib = pytest.importorskip("nibabel")
    pd = pytest.importorskip("pandas")
    from neurocircuit.data.public import load_run
    from neurocircuit.data.voxels import load_voxels, voxel_path
    from neurocircuit.scripts import prepare_public
    space, frames = "MNI152NLin2009cAsym", 60
    func, anat = tmp_path / "fmriprep" / "sub-1" / "func", tmp_path / "fmriprep" / "sub-1" / "anat"
    func.mkdir(parents=True)
    anat.mkdir()
    atlas = tmp_path / f"atlas_space-{space}_dseg.nii.gz"
    nib.save(nib.Nifti1Image(np.array([1, 1, 2, 2], np.int16).reshape(4, 1, 1), np.eye(4)), atlas)
    roi = tmp_path / "map.tsv"
    roi.write_text("roi_id\tlabel\nC_a\t1\nS_b\t2\n")
    rng = np.random.default_rng(7)
    motion = rng.normal(size=(frames, 6))
    data = (100 + rng.normal(size=(4, frames)) + rng.normal(size=(4, 1)) * motion[:, 0]).astype(np.float32)
    img = nib.Nifti1Image(data.reshape(4, 1, 1, frames), np.eye(4))
    img.header.set_xyzt_units("mm", "sec")
    nib.save(img, func / f"sub-1_task-rest_space-{space}_desc-preproc_bold.nii.gz")
    confounds = pd.DataFrame(motion, columns=["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"])
    confounds["framewise_displacement"] = np.r_[np.nan, np.full(frames - 1, .1)]
    confounds.to_csv(func / "sub-1_task-rest_desc-confounds_timeseries.tsv", sep="\t", index=False)
    for label, values in (("GM", [.8, .4, .5, .5]), ("WM", [.1, .5, .4, .4]), ("CSF", [.1, .1, .1, .1])):
        nib.save(nib.Nifti1Image(np.array(values, np.float32).reshape(4, 1, 1), np.eye(4)),
                 anat / f"sub-1_space-{space}_label-{label}_probseg.nii.gz")
    out = tmp_path / "runs"
    monkeypatch.setattr("sys.argv", ["prepare_public", "bids", "--derivatives", str(tmp_path / "fmriprep"),
        "--atlas", str(atlas), "--roi-map", str(roi), "--space", space, "--dataset", "ds",
        "--out-dir", str(out), "--motion-regress", "--save-voxels"])
    prepare_public.main()
    rec = load_run(out / "run-00000.npz")
    pv = load_voxels(voxel_path(out / "run-00000.npz"), rec)  # checks it pools to rec
    assert rec.metadata["motion_regression"] and pv.metadata["motion_regression"]
    assert sorted(pv.features) == ["csf", "gm", "wm"] and np.allclose(pv.features["gm"], [.8, .4, .5, .5])
    # Regressed: orthogonal to the (demeaned) motion regressors, with the mean kept.
    assert np.abs(pv.voxels.astype(np.float64) @ (motion[:, 0] - motion[:, 0].mean())).max() < 1e-2
    with pytest.raises(FileExistsError):
        prepare_public.main()


def _runs_with_voxels(tmp_path, n_runs=4, frames=40, per_parcel=3):
    """public150 runs whose parcels are weighted means of per_parcel random voxels."""
    from neurocircuit.data.public import save_run
    from neurocircuit.data.schema import TimeseriesRecord
    from neurocircuit.data.voxels import ParcelVoxels, save_voxels, voxel_path
    ids = [r.roi_id for r in rois150()]
    rng = np.random.default_rng(3)
    parcel = np.repeat(np.arange(150), per_parcel)
    ijk = np.stack([parcel, np.tile(np.arange(per_parcel), 150), np.zeros_like(parcel)], 1)
    paths = []
    for i in range(n_runs):
        pv = ParcelVoxels((100 + rng.normal(size=(len(parcel), frames))).astype(np.float32), parcel,
            rng.uniform(.5, 1.5, len(parcel)).astype(np.float32), ids, ijk, np.eye(4),
            {"gm": rng.uniform(size=len(parcel)).astype(np.float32)},
            {"subject_id": str(i), "run_id": "run-rest", "dataset": "test"})
        rec = TimeseriesRecord(str(i), "none", "run-rest", "test", 1.,
            pv.parcel_series().astype(np.float32), ids, metadata={"processing": "synthetic"})
        paths.append(save_run(tmp_path / f"run-{i}.npz", rec))
        save_voxels(voxel_path(paths[-1]), pv)
    return paths


def test_voxel_companion_roundtrip_and_checks(tmp_path):
    from dataclasses import replace
    from neurocircuit.data.public import load_run
    from neurocircuit.data.voxels import ParcelVoxels, load_voxels, voxel_path
    paths = _runs_with_voxels(tmp_path, n_runs=2)
    assert voxel_path(paths[0]) == tmp_path / "run-0" / "voxels.npz"
    rec = load_run(paths[0])
    pv = load_voxels(voxel_path(paths[0]), rec)
    assert pv.voxels.shape == (450, 40) and list(pv.features) == ["gm"]
    assert pv.metadata["subject_id"] == "0" and np.allclose(pv.parcel_series(), rec.timeseries, atol=1e-4)
    with pytest.raises(ValueError, match="another run"):
        load_voxels(voxel_path(paths[1]), rec)
    with pytest.raises(ValueError, match="reproduce"):
        load_voxels(voxel_path(paths[0]), replace(rec, timeseries=rec.timeseries + np.float32(.1)))
    with pytest.raises(ValueError, match="length"):
        load_voxels(voxel_path(paths[0]), replace(rec, timeseries=rec.timeseries[:, :30]))
    with pytest.raises(ValueError, match="positive weight"):
        replace(pv, weight=np.where(pv.parcel == 7, 0, pv.weight).astype(np.float32)).validate()


def test_segment_softmax_matches_a_per_parcel_softmax():
    import torch
    from neurocircuit.models.voxel_pooling import segment_softmax
    segment = torch.tensor([2, 0, 0, 1, 2, 2, 0])
    # Large logits: exp() would overflow without the per-segment shift.
    logits = torch.randn(7, 5, generator=torch.Generator().manual_seed(0)) * 30 + 500
    for x in (logits, logits[:, 0]):
        w = segment_softmax(x, segment, 3)
        for s in range(3):
            assert torch.allclose(w[segment == s], torch.softmax(x[segment == s], 0), atol=1e-6)


def test_learned_pooling_starts_at_the_stored_parcels():
    import torch
    from neurocircuit.data.voxels import ParcelVoxels
    from neurocircuit.models.voxel_pooling import COMPUTED_FEATURES, LearnedParcelPooling, pooling_inputs
    rng = np.random.default_rng(5)
    parcel = np.array([0, 0, 0, 1, 2, 2, 2, 2])
    weight = np.array([.8, .4, 0, 1, .3, .3, .9, .5], np.float32)  # voxel 2 carries no weight
    pv = ParcelVoxels(rng.normal(100, 3, size=(8, 30)).astype(np.float32), parcel, weight,
        ["a", "b", "c"], np.stack([np.arange(8), np.zeros(8, int), np.zeros(8, int)], 1),
        np.diag([2., 2, 2, 1]), {"gm": weight.copy()})
    pv.validate()
    window = slice(4, 30)
    inputs, names = pooling_inputs(pv, window)
    assert names == ["gm", *COMPUTED_FEATURES] and inputs["features"].shape == (8, len(names))
    ref = pv.parcel_series()[:, window]
    ref = torch.as_tensor(ref - ref.mean(1, keepdims=True), dtype=torch.float32)
    for dynamic in (False, True):
        pool = LearnedParcelPooling(3, len(names), dynamic=dynamic)
        out = pool(**inputs)
        assert torch.allclose(out, ref, atol=1e-4)
        w = pool.weights(**inputs)
        assert w.shape == ((8, 26) if dynamic else (8,))
        sums = torch.zeros(3, *w.shape[1:]).index_add(0, inputs["parcel"], w)
        assert torch.allclose(sums, torch.ones_like(sums))
        (out * torch.randn(out.shape)).sum().backward()
        grads = {k: p.grad for k, p in pool.named_parameters()}
        assert grads["mlp.2.weight"].abs().sum() > 0 and grads["region_gain"].abs().sum() > 0
        if dynamic:
            assert grads["dynamic_gain"].abs().sum() > 0


def test_learned_pooling_downweights_noisy_voxels():
    """Two of each parcel's four voxels carry a slow signal, the other two mostly loud
    noise. Trained to predict the stored plain-mean parcels one frame ahead, the pooling
    learns to favour the signal voxels: only their part of the parcel is predictable."""
    import torch
    from neurocircuit.data.voxels import ParcelVoxels
    from neurocircuit.models.voxel_pooling import LearnedParcelPooling, pooling_inputs
    torch.manual_seed(0)
    rng = np.random.default_rng(6)
    R, T = 12, 300
    signal = np.zeros((R, T))
    for t in range(1, T):
        signal[:, t] = .9 * signal[:, t - 1] + rng.normal(size=R)
    parcel = np.repeat(np.arange(R), 4)
    noisy = np.tile([False, False, True, True], R)
    vox = 100 + signal[parcel] + rng.normal(size=(4 * R, T)) * np.where(noisy, 6., .3)[:, None]
    pv = ParcelVoxels(vox.astype(np.float32), parcel, np.ones(4 * R, np.float32),
        [str(r) for r in range(R)], np.stack([parcel, np.tile(np.arange(4), R), 0 * parcel], 1), np.eye(4))
    inputs, names = pooling_inputs(pv, slice(0, T))
    z = lambda x: (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)
    target = z(torch.as_tensor(pv.parcel_series(), dtype=torch.float32))

    def fit(learn_pooling):
        pool = LearnedParcelPooling(R, len(names))
        coef = torch.zeros(R, 1, requires_grad=True)
        opt = torch.optim.Adam([coef, *(pool.parameters() if learn_pooling else [])], lr=.05)
        for _ in range(300):
            x = z(pool(**inputs))
            loss = ((target[:, 1:] - coef * x[:, :-1]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return float(loss.detach()), pool.weights(**inputs).detach()

    mean_loss, _ = fit(False)
    learned_loss, w = fit(True)
    assert learned_loss < mean_loss - .1
    assert float(w[torch.as_tensor(~noisy)].sum()) / R > .8  # signal voxels' share per parcel


def test_fit_public_with_learned_pooling(tmp_path):
    import torch
    from neurocircuit.data.voxels import voxel_path
    from neurocircuit.models.voxel_pooling import COMPUTED_FEATURES
    from neurocircuit.scripts.train_public import fit_public
    torch.set_num_threads(1)
    paths = _runs_with_voxels(tmp_path)
    kw = dict(epochs=1, max_frames=30, max_lag_seconds=2, d_model=8, interaction_dim=4)
    base = fit_public(paths, tmp_path / "mean", **kw)
    assert base["config"]["parcel_pooling"] == "mean" and "pooling" not in base
    assert "pooled_input_correlation" not in base["runs"][0]
    baselines = ("persistence_mse", "train_ar1_mse", "train_var1_mse", "train_var1_pooled_mse")
    for pooling in ("learned", "learned-dynamic"):
        rep = fit_public(paths, tmp_path / pooling, parcel_pooling=pooling, **kw)
        assert rep["config"]["parcel_pooling"] == pooling
        assert rep["pooling"]["feature_names"] == ["gm", *COMPUTED_FEATURES]
        assert (rep["pooling"]["dynamic_gain"] is None) == (pooling == "learned")
        ck = torch.load(tmp_path / pooling / "model.pt", weights_only=False)
        assert ck["pooling_feature_names"] == rep["pooling"]["feature_names"]
        assert "region_gain" in ck["pooling_state_dict"]
        for a, b in zip(base["runs"], rep["runs"]):
            # Targets and baselines are the stored parcels under every pooling.
            assert all(a[k] == b[k] for k in baselines)
            assert -1 <= b["pooled_input_correlation"] <= 1 + 1e-6
    # Untrained, learned pooling is the stored parcels: same model, same scores.
    tiny = {**kw, "lr": 1e-12}
    a = fit_public(paths, tmp_path / "mean_tiny", **tiny)
    b = fit_public(paths, tmp_path / "dynamic_tiny", parcel_pooling="learned-dynamic", **tiny)
    for x, y in zip(a["runs"], b["runs"]):
        assert y["dynamics_mse"] == pytest.approx(x["dynamics_mse"], rel=1e-4)
        assert y["pooled_input_correlation"] == pytest.approx(1, abs=1e-5)
    # Statistics from earlier frames only keep both guarantees.
    c = fit_public(paths, tmp_path / "past_tiny", parcel_pooling="learned-dynamic", past_voxel_stats=4, **tiny)
    assert c["config"]["past_voxel_stats"] == 4
    for x, y in zip(a["runs"], c["runs"]):
        assert all(x[k] == y[k] for k in baselines)
        assert y["dynamics_mse"] == pytest.approx(x["dynamics_mse"], rel=1e-4)
    fit_public(paths, tmp_path / "past", parcel_pooling="learned", past_voxel_stats=4, **kw)
    for bad in ({"past_voxel_stats": 4}, {"parcel_pooling": "gm", "past_voxel_stats": 4},
                {"parcel_pooling": "learned", "past_voxel_stats": -1}):
        with pytest.raises(ValueError, match="past_voxel_stats"):
            fit_public(paths, tmp_path / "bad_past", **bad, **kw)
    with pytest.raises(ValueError, match="BOLD"):
        fit_public(paths, tmp_path / "neural", mode="neural", parcel_pooling="learned", **kw)
    with pytest.raises(ValueError, match="parcel_pooling"):
        fit_public(paths, tmp_path / "bad", parcel_pooling="median", **kw)
    voxel_path(paths[0]).unlink()
    with pytest.raises(FileNotFoundError):
        fit_public(paths, tmp_path / "missing", parcel_pooling="learned", **kw)


def test_fit_public_with_gray_matter_pooling(tmp_path):
    import torch
    from dataclasses import replace
    from neurocircuit.data.voxels import load_voxels, save_voxels, voxel_path
    from neurocircuit.scripts.train_public import fit_public
    torch.set_num_threads(1)
    paths = _runs_with_voxels(tmp_path)
    kw = dict(epochs=1, max_frames=30, max_lag_seconds=2, d_model=8, interaction_dim=4)
    base = fit_public(paths, tmp_path / "mean", **kw)
    gm = fit_public(paths, tmp_path / "gm", parcel_pooling="gm", **kw)
    assert gm["config"]["parcel_pooling"] == "gm" and "pooling" not in gm
    assert "pooling_state_dict" not in torch.load(tmp_path / "gm" / "model.pt", weights_only=False)
    baselines = ("persistence_mse", "train_ar1_mse", "train_var1_mse", "train_var1_pooled_mse")
    for a, b in zip(base["runs"], gm["runs"]):
        assert all(a[k] == b[k] for k in baselines)  # same stored targets
        assert b["pooled_input_correlation"] < .99   # but a different input
    # With gray-matter fractions equal to the run's own weights, the input is the run itself.
    for p in paths:
        pv = load_voxels(voxel_path(p))
        save_voxels(voxel_path(p), replace(pv, features={"gm": pv.weight.copy()}))
    with pytest.raises(ValueError, match="No positive weight"):
        pv.parcel_series(np.zeros_like(pv.weight))
    tiny = {**kw, "lr": 1e-12}
    a = fit_public(paths, tmp_path / "mean_tiny", **tiny)
    b = fit_public(paths, tmp_path / "gm_same", parcel_pooling="gm", **tiny)
    for x, y in zip(a["runs"], b["runs"]):
        assert y["dynamics_mse"] == pytest.approx(x["dynamics_mse"], rel=1e-4)
        assert y["pooled_input_correlation"] == pytest.approx(1, abs=1e-5)
    for p in paths:
        save_voxels(voxel_path(p), replace(load_voxels(voxel_path(p)), features={}))
    with pytest.raises(ValueError, match="gray-matter"):
        fit_public(paths, tmp_path / "no_gm", parcel_pooling="gm", **kw)


def _autocorrelated_voxels(rng, per_parcel=(5, 8, 6, 7), frames=50):
    """ParcelVoxels whose voxels share a slow parcel signal, around very different baselines."""
    from neurocircuit.data.voxels import ParcelVoxels
    parcel = np.repeat(np.arange(len(per_parcel)), per_parcel)
    V = len(parcel)
    shared = np.cumsum(rng.normal(size=(len(per_parcel), frames)), 1) * .3
    noise = np.zeros((V, frames))
    for t in range(1, frames):
        noise[:, t] = .5 * noise[:, t - 1] + rng.normal(size=V)
    y = (rng.uniform(500, 1500, (V, 1)) + rng.uniform(.5, 2, (V, 1)) * shared[parcel]
         + rng.uniform(.5, 3, (V, 1)) * noise)
    return ParcelVoxels(y.astype(np.float32), parcel, rng.uniform(.5, 1.5, V).astype(np.float32),
                        [f"C_{i}" for i in range(len(per_parcel))], rng.integers(0, 20, (V, 3)), np.eye(4),
                        {"gm": rng.uniform(size=V).astype(np.float32)})


def test_past_voxel_stats_are_the_statistics_of_earlier_frames():
    import torch
    from neurocircuit.models.voxel_pooling import COMPUTED_FEATURES, pooling_inputs
    pv = _autocorrelated_voxels(np.random.default_rng(0))
    k, start, stop = 7, 2, 50
    past, names = pooling_inputs(pv, slice(start, stop), stats_every=k)
    blocks = -(-(stop - start) // k)
    assert past["features"].shape == (len(pv.parcel), blocks, len(names))
    assert torch.equal(past["block"], torch.arange(stop - start) // k)
    signal = [names.index(c) for c in COMPUTED_FEATURES if c != "centroid_distance"]
    static = [j for j in range(len(names)) if j not in signal]
    whole, _ = pooling_inputs(pv, slice(start, stop))
    # The first block has no earlier frames: no signal statistics, no per-frame scale.
    assert torch.all(past["features"][:, 0, signal] == 0) and torch.isinf(past["scale"][:, 0]).all()
    for b in range(blocks):
        assert torch.allclose(past["features"][:, b, static], whole["features"][:, static], atol=1e-6)
    for b in range(1, blocks):
        prefix, _ = pooling_inputs(pv, slice(start, start + b * k))
        assert torch.allclose(past["features"][:, b], prefix["features"], atol=1e-4)
        assert torch.allclose(past["scale"][:, b], prefix["scale"], rtol=1e-5)
        # Voxels are centred on the first frame, so the offset is the prefix mean minus it.
        y = pv.voxels[:, start:start + b * k].astype(np.float64)
        assert np.allclose(past["offset"][:, b].numpy() + y[:, 0], y.mean(1), rtol=1e-6)
    with pytest.raises(ValueError, match="stats_every"):
        pooling_inputs(pv, slice(start, stop), stats_every=2)


def test_past_voxel_stats_never_look_ahead():
    import torch
    from dataclasses import replace
    from neurocircuit.models.voxel_pooling import LearnedParcelPooling, pooling_inputs
    rng = np.random.default_rng(1)
    pv = _autocorrelated_voxels(rng)
    torch.manual_seed(0)

    def run(pool, voxels, every, weights=False):
        tensors = pooling_inputs(replace(pv, voxels=voxels.astype(np.float32)), slice(0, 50), stats_every=every)[0]
        with torch.no_grad():
            return pool.weights(**tensors) if weights else pool(**tensors)

    for dynamic in (False, True):
        pool = LearnedParcelPooling(len(pv.roi_ids), 6, dynamic=dynamic)
        with torch.no_grad():
            for prm in pool.parameters():
                prm.normal_(0, .5)
        base = run(pool, pv.voxels, 7)
        for s in (1, 7, 10, 30, 45):  # block starts and frames inside blocks
            later = pv.voxels.copy()
            later[:, s:] += rng.normal(0, 5, later[:, s:].shape)
            assert torch.equal(run(pool, later, 7)[:, :s], base[:, :s])
            # Statistics of the whole run would have changed the weights of earlier frames.
            w0, w1 = run(pool, pv.voxels, 0, True), run(pool, later, 0, True)
            assert not torch.allclose(w1[:, :s] if dynamic else w1, w0[:, :s] if dynamic else w0)
