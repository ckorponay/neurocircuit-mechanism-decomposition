"""Student entry point: download Open-fMIND or extract a local BIDS derivative."""
import argparse
from pathlib import Path
from neurocircuit.data.public import entity, extract_bids_run, save_run, template_entity


def find_probseg(derivatives, bold, space, label="GM"):
    """The subject's fMRIPrep tissue probability map for `label` in template `space`."""
    sub, ses = entity(bold, "sub"), entity(bold, "ses")
    hits = [p for p in sorted((Path(derivatives) / f"sub-{sub}").rglob(f"*_label-{label}_probseg.nii.gz"))
            if entity(p, "sub") == sub and template_entity(p) == space]
    # Session-specific anatomy, when fMRIPrep wrote it, beats the subject-level one.
    if ses and any(entity(p, "ses") == ses for p in hits):
        hits = [p for p in hits if entity(p, "ses") == ses]
    if len(hits) != 1:
        raise ValueError(f"Expected one sub-{sub} label-{label}_probseg in space {space}, found "
                         f"{[p.name for p in hits]}. Include {space} in fMRIPrep --output-spaces.")
    return hits[0]


def find_confounds(bold):
    """fMRIPrep confounds for a run; before fMRIPrep 20.2 they were *_desc-confounds_regressors.tsv."""
    # fMRIPrep confounds do not carry space or resolution entities.
    stem = "_".join(x for x in bold.name.removesuffix(".nii.gz").split("_")
                    if not x.startswith(("space-","res-","desc-")) and x!="bold")
    for suffix in ("timeseries", "regressors"):
        path = bold.with_name(f"{stem}_desc-confounds_{suffix}.tsv")
        if path.exists():
            return path
    raise FileNotFoundError(f"No fMRIPrep confounds for {bold.name}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="source",required=True)
    hf=sub.add_parser("openfmind")
    hf.add_argument("--out-dir",required=True)
    hf.add_argument("--max-runs",type=int,default=10)
    hf.add_argument("--dataset")
    hf.add_argument("--revision",default="main")
    hf.add_argument("--task-type",choices=["rest","task"],default="rest")
    hf.add_argument("--confounds",action="store_true",help="Download exact matched fMRIPrep confound TSV")
    hf.add_argument("--motion-regress",action="store_true",help="Regress 24 motion regressors without scrubbing")
    hf.add_argument("--max-fd-fraction",type=float,help="Skip runs with larger fraction FD > 0.5 mm")
    bids=sub.add_parser("bids")
    bids.add_argument("--derivatives",required=True)
    bids.add_argument("--atlas",required=True)
    bids.add_argument("--roi-map",required=True)
    bids.add_argument("--space",required=True)
    bids.add_argument("--dataset",required=True)
    bids.add_argument("--out-dir",required=True)
    bids.add_argument("--max-runs",type=int,default=10)
    bids.add_argument("--task",default="rest")
    bids.add_argument("--min-coverage",type=float,default=.8)
    bids.add_argument("--motion-regress",action="store_true")
    bids.add_argument("--max-fd-fraction",type=float)
    bids.add_argument("--voxel-weights",choices=["gm"],
        help="gm: average each cortical parcel weighted by every voxel's gray-matter fraction, "
             "from the subject's fMRIPrep label-GM_probseg in --space. Subcortical parcels stay "
             "plain means: T1 tissue maps call most of the thalamus and pallidum white matter")
    a=p.parse_args()
    if a.source=="openfmind":
        from neurocircuit.data.openfmind import download_runs
        download_runs(a.out_dir,max_runs=a.max_runs,dataset=a.dataset,revision=a.revision,task_type=a.task_type,confounds=a.confounds,
                      motion_regress=a.motion_regress,max_fd_fraction=a.max_fd_fraction)
    else:
        from neurocircuit.preprocessing.rapidtide_adapter import load_roi_label_map
        files=[f for f in sorted(Path(a.derivatives).rglob("*desc-preproc_bold.nii.gz"))
               if entity(f,"space")==a.space and (a.task=="all" or entity(f,"task")==a.task)]
        if not files or a.max_runs < 1:
            raise ValueError("No matching preprocessed NIfTIs or invalid run count")
        weighted=None
        if a.voxel_weights:
            # Cortical regions are C_* in both public150 and cbgtc_v1.
            weighted=[i for i in load_roi_label_map(a.roi_map)[0] if i.startswith("C_")]
            if not weighted:
                raise ValueError("--voxel-weights gm weights cortical (C_*) ROIs; the ROI map has none")
        for i,f in enumerate(files[:a.max_runs]):
            mask=f.with_name(f.name.replace("desc-preproc_bold","desc-brain_mask"))
            rec=extract_bids_run(f,a.atlas,a.roi_map,dataset=a.dataset,atlas_space=a.space,
                  brain_mask=mask if mask.exists() else None,min_coverage=a.min_coverage,
                  voxel_weights=find_probseg(a.derivatives,f,a.space) if a.voxel_weights else None,
                  weighted_rois=weighted)
            if a.motion_regress or a.max_fd_fraction is not None:
                import pandas as pd
                from neurocircuit.data.public import motion_qc
                rec=motion_qc(rec,pd.read_csv(find_confounds(f),sep="\t"),regress=a.motion_regress,max_fd_fraction=a.max_fd_fraction)
            out=Path(a.out_dir)/f"run-{i:05d}.npz"
            if out.exists():
                raise FileExistsError(out)
            save_run(out,rec)
            print(out,flush=True)

if __name__=="__main__":
    main()
