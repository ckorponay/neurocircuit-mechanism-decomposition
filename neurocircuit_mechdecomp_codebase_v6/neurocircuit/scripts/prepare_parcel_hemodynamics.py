"""Run experimental parcel-level RAPIDTIDE, optionally estimate rsHRF kernels."""
import argparse
from pathlib import Path
from neurocircuit.data.public import load_run,save_run
from neurocircuit.preprocessing.parcel_hemodynamics import rapidtide_parcels,estimate_rshrf

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",required=True)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--rshrf",action="store_true")
    p.add_argument("--nprocs",type=int,default=1)
    p.add_argument("--null-reps",type=int,default=1000)
    p.add_argument("--passes",type=int,default=3)
    a=p.parse_args()
    files=sorted(Path(a.runs).glob("*.npz"))
    if not files:
        raise ValueError("No portable run NPZs")
    for path in files:
        rec=load_run(path)
        target=Path(a.out_dir)/path.stem
        clean=rapidtide_parcels(rec,target/"rapidtide",nprocs=a.nprocs,null_reps=a.null_reps,passes=a.passes)
        if a.rshrf:
            estimate_rshrf(clean,target/"rshrf",n_jobs=a.nprocs)
        save_run(Path(a.out_dir)/path.name,clean)
        print(f"Saved {path.name}; valid vascular fit fraction {clean.metadata['rapidtide_fit_fraction']:.2f}")

if __name__=="__main__":
    main()
