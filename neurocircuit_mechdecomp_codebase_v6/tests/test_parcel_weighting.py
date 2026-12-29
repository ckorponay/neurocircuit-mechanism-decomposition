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
