"""Build the public150 label image (Schaefer100 7-network + Tian 3T S3) in one template.

Open-fMIND ships public150 only as pre-averaged parcel time series. This label image
lets `prepare_public bids` extract the same 150 regions from voxelwise fMRIPrep
derivatives, which the voxel-weighting options need. Both sources must already be
defined in the requested template (e.g. TemplateFlow Schaefer2018 and Tian's
`_2009cAsym` file for MNI152NLin2009cAsym); nothing is warped between templates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurocircuit.atlas.public150 import _norm, rois150
from neurocircuit.scripts.build_cbgtc_v1 import (
    _lazy_import_nibabel, _read_schaefer_tsv, _read_simple_labels,
)

LABELS_TSV = "public150_labels.tsv"


def write_label_table(out_dir):
    """roi_id/label table read by prepare_public bids --roi-map (label = 1 + position)."""
    path = Path(out_dir) / LABELS_TSV
    rows = ["roi_id\tlabel\tsource_label"]
    rows += [f"{r.roi_id}\t{i}\t{r.source_label}" for i, r in enumerate(rois150(), start=1)]
    path.write_text("\n".join(rows) + "\n")
    return path


def build_labels(schaefer, schaefer_names, tian, tian_names):
    """Combine two integer label arrays on one grid into public150 labels 1..150.

    schaefer_names/tian_names map source integer label -> source name. Subcortical
    labels overwrite cortical ones where the sources overlap (as in cbgtc_v1);
    the number of overwritten voxels per region is returned for QC.
    """
    rois = rois150()
    out = np.zeros(schaefer.shape, dtype=np.int16)
    qc = {"voxel_counts": {}, "overwrites": {}}
    for start, stop, source, names, kind in ((0, 100, schaefer, schaefer_names, "Schaefer"),
                                             (100, 150, tian, tian_names, "Tian S3")):
        lookup = {_norm(v): k for k, v in names.items()}
        if len(lookup) != len(names):
            raise ValueError(f"{kind} label names are not unique")
        for label, roi in enumerate(rois[start:stop], start=start + 1):
            src = lookup.get(_norm(roi.source_label))
            if src is None:
                raise KeyError(f"{kind} label not found: {roi.source_label}")
            m = source == src
            if not m.any():
                raise ValueError(f"empty {kind} source label {roi.source_label}")
            if start:
                qc["overwrites"][roi.roi_id] = int(np.count_nonzero(m & (out != 0)))
            out[m] = label
            qc["voxel_counts"][roi.roi_id] = int(m.sum())
    missing = sorted(set(range(1, 151)) - set(np.unique(out).tolist()))
    if missing:
        raise ValueError(f"public150 labels empty after overlap: {missing}")
    return out, qc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schaefer-atlas", required=True,
                    help="Schaefer2018 100Parcels7Networks integer NIfTI; defines the output grid")
    ap.add_argument("--schaefer-labels", required=True, help="TemplateFlow/CBIG label table")
    ap.add_argument("--tian-s3-atlas", required=True, help="Tian_Subcortex_S3_3T NIfTI in the same template")
    ap.add_argument("--tian-s3-labels", required=True, help="Official Tian S3 3T label text file")
    ap.add_argument("--space", required=True, choices=["MNI152NLin6Asym", "MNI152NLin2009cAsym"])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    nib, resample_from_to = _lazy_import_nibabel()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sch_img = nib.load(args.schaefer_atlas)
    if len(sch_img.shape) != 3:
        raise ValueError("Schaefer atlas must be a 3D integer label image")
    # Same template, different grid: nearest neighbour only, never a template warp.
    tian_img = resample_from_to(nib.load(args.tian_s3_atlas), sch_img, order=0)
    sch = np.rint(np.asarray(sch_img.dataobj)).astype(np.int32)
    tian = np.rint(np.asarray(tian_img.dataobj)).astype(np.int32)
    labels, qc = build_labels(sch, _read_schaefer_tsv(args.schaefer_labels),
                              tian, _read_simple_labels(args.tian_s3_labels))
    header = sch_img.header.copy()
    header.set_data_dtype(np.int16)
    name = f"public150_{args.space}_dseg.nii.gz"
    nib.save(nib.Nifti1Image(labels, sch_img.affine, header), out / name)
    write_label_table(out)
    qc.update(space=args.space, schaefer=str(args.schaefer_atlas), tian_s3=str(args.tian_s3_atlas))
    (out / f"public150_{args.space}_build_qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    print(f"wrote {out / name} and {out / LABELS_TSV}")


if __name__ == "__main__":
    main()
