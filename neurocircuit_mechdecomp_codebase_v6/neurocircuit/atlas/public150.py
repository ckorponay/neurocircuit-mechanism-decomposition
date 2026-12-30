"""Separate exploratory graph; Tian anterior/posterior GP are NOT GPe/GPi."""
from pathlib import Path
import numpy as np
from neurocircuit.atlas.cbgtc_v1 import (
    ROI, _cortical_rois, _tian_striatum_s3_rois, _cortical_network, _allow_group,
)


def rois150():
    cortex = _cortical_rois()
    names = Path(__file__).with_name("schaefer100_labels.txt").read_text().splitlines()
    cortex = [ROI(r.roi_id, r.group, r.structure, r.hemisphere, r.source_atlas,
                  name, r.role) for r, name in zip(cortex, names)]
    assert len(cortex) == 100
    rois = cortex + _tian_striatum_s3_rois()
    for hemi, suffix in (("L", "lh"), ("R", "rh")):
        for group, struct, entries in (
            ("Th", "thalamus", [(x, "THA-"+x) for x in
                ("VPm", "VPl", "VAi", "VAs", "DAm", "DAl", "DP")]),
            ("A", "amygdala", [("Lat", "lAMY"), ("Med", "mAMY")]),
            ("H", "hippocampus", [("HeadM", "HIP-head-m"), ("HeadL", "HIP-head-l"),
                                 ("Body", "HIP-body"), ("Tail", "HIP-tail")]),
            ("GP", "pallidum", [("Post", "pGP"), ("Ant", "aGP")]),
        ):
            for short, label in entries:
                rois.append(ROI(f"{group}_{hemi}_{short}", group, struct, hemi,
                    "Tian2020_3T_S3", f"{label}-{suffix}", "exploratory"))
    assert len(rois) == 150 and len({r.roi_id for r in rois}) == 150
    return rois


SUBCORTICAL_GROUPS = ("S", "Th", "H", "A", "GP")


def within_subcortical_mask(rois):
    """Every ordered pair of distinct regions inside one subcortical structure (striatum,
    thalamus, hippocampus, amygdala, pallidum), both hemispheres: 642 edges for rois150."""
    groups = np.array([r.group for r in rois])
    mask = np.zeros((len(rois), len(rois)), dtype=bool)
    for g in SUBCORTICAL_GROUPS:
        mask |= np.outer(groups == g, groups == g)
    np.fill_diagonal(mask, False)
    return mask


def masks150(within_subcortical=False):
    """Return (routing, dynamics) [R_src,R_tgt] masks. within_subcortical adds
    within_subcortical_mask to the dynamics (SSM) mask only; routing is unchanged."""
    rois = rois150()
    routing = np.zeros((150, 150), dtype=bool)
    for src, tgt in (("C","A"),("A","C"),("C","H"),("H","C"),("C","Th"),
                     ("Th","C"),("A","H"),("H","A"),("C","S"),("A","S"),
                     ("H","S"),("Th","S"),("S","GP"),("GP","Th"),("GP","S")):
        _allow_group(routing, rois, src, tgt)
    dyn = routing.copy()
    cortical = _cortical_rois()
    for i, s in enumerate(cortical):
        for j, t in enumerate(cortical):
            if i != j and _cortical_network(s) == _cortical_network(t):
                dyn[i,j] = True
    if within_subcortical:
        dyn |= within_subcortical_mask(rois)
    return routing, dyn


def _norm(label):
    if not isinstance(label, str):
        raise ValueError("ROI labels must be names rather than unverified numeric indices")
    # Only harmless punctuation/whitespace normalization; retain hemisphere and identity.
    return "".join(c.lower() for c in label if c.isalnum())


def order150(cortex_labels, tian_labels):
    """Return positions in the two arrays, fail closed for unrecognized labels."""
    rois = rois150()
    result = []
    for supplied, expected in ((cortex_labels, rois[:100]), (tian_labels, rois[100:])):
        names = [_norm(x) for x in supplied]
        # Nilearn may add a background label (but then length must be handled by reader).
        if len(names) != len(expected) or len(set(names)) != len(names):
            raise ValueError("ROI label count or uniqueness mismatch")
        lookup = {v:i for i,v in enumerate(names)}
        try:
            order = [lookup[_norm(r.source_label)] for r in expected]
        except KeyError as exc:
            raise ValueError(f"Unrecognized atlas label {exc}; inspect ROILabels, never guess order") from exc
        result.append(order)
    return tuple(result)
