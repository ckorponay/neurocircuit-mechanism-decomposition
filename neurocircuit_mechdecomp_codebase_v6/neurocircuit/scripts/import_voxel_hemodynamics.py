"""Bridge existing prepare_hemodynamics output into the public neural training driver."""
import argparse
import json
from pathlib import Path
import numpy as np
from neurocircuit.data.public import load_run,save_run
from neurocircuit.data.schema import TimeseriesRecord
from neurocircuit.preprocessing.parcel_hemodynamics import estimate_rshrf

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,help="Portable original run extracted from the same BOLD")
    p.add_argument("--prepared",required=True,help="Output directory from prepare_hemodynamics")
    p.add_argument("--out-dir",required=True)
    p.add_argument("--n-jobs",type=int,default=1)
    a=p.parse_args()
    path=Path(a.run)
    r=load_run(path)
    directory=Path(a.prepared)
    prov=json.loads((directory/"hemodynamics_provenance.json").read_text())
    if prov["roi_schema_hash"]!=r.schema_hash or not np.isclose(prov["tr_seconds"],r.tr_seconds):
        raise ValueError("Voxelwise adapter ROI order/TR mismatch")
    original=Path(r.metadata["path"]).resolve()
    expected=Path(prov.get("denoise_source") or prov["rapidtide_source"]).resolve()
    if original!=expected:
        raise ValueError("Original run path and RAPIDTIDE denoising input differ")
    x=np.load(directory/"rshrf_input_cleaned_roi_TxR.npy").T.astype(np.float32)
    if x.shape!=r.timeseries.shape or not np.isfinite(x).all():
        raise ValueError("Cleaned output has wrong shape or nonfinite values")
    rec=TimeseriesRecord(r.subject_id,r.visit_id,r.run_id,r.dataset,r.tr_seconds,x,
        r.roi_ids,r.valid_mask,r.site,r.scanner,{**r.metadata,"processing":"voxel_rapidtide_cleaned",
        "voxel_provenance":str(directory/"hemodynamics_provenance.json")})
    root=Path(a.out_dir)
    if (root/path.name).exists():
        raise FileExistsError(root/path.name)
    estimate_rshrf(rec,root/path.stem/"rshrf",n_jobs=a.n_jobs)
    save_run(root/path.name,rec)

if __name__=="__main__":
    main()
