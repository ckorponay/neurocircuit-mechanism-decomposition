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
