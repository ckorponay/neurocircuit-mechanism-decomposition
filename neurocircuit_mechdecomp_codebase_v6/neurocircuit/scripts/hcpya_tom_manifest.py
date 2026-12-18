"""Inventory legacy AFNI+RIPTiDe HCP-YA resting volumes and original censor vectors.

Select four runs per subject with a sufficiently long contiguous uncensored
segment. No image loading, no joining separated time intervals, no imputing
censored frames. Legacy smoothed, bandpassed inputs are for feasibility only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import re

from neurocircuit.scripts.hcpya_manifest import RUNS, write_tsv

SOURCE = "tommethod_rapidtide_no_fix"


def read_censor(path, frames=1200):
    # AFNI 1d_tool.py *_censor.1D has one keep (1) / reject (0) per TR.
    values=[]
    for line in Path(path).read_text().splitlines():
        values.extend(float(v) for v in line.split("#",1)[0].split())
    if len(values)!=frames or any(v not in (0.,1.) for v in values):
        raise ValueError(f"Expected {frames} binary censor entries: {path}")
    return [int(v) for v in values]


def longest_span(valid, trim=20):
    if not 0<=trim<len(valid):
        raise ValueError("Invalid initial trim")
    best=(trim,trim)
    start=trim
    for i in range(trim,len(valid)+1):
        if i==len(valid) or not valid[i]:
            if i-start>best[1]-best[0]:
                best=(start,i)
            start=i+1
    return best


def inventory(cleaned_root, afni_root, min_frames=400):
    if not 1<=min_frames<=1180:
        raise ValueError("Expected 1..1180 minimum contiguous frames")
    root,afni=map(Path,(cleaned_root,afni_root))
    if not root.is_dir():
        raise FileNotFoundError(root)
    groups={}
    for run in RUNS:
        short=run.removeprefix("rfMRI_")
        for p in sorted((root/short).glob(f"rapidtide_*_{short}_desc-lfofilterCleaned_bold.nii.gz")):
            sid=p.name.split("_")[1]
            if p.is_file() and re.fullmatch(r"\d{6}",sid):
                groups.setdefault(sid,{})[run]=p
    if not groups:
        raise ValueError("No recognized resting cleaned images")
    rows=[]
    for sid,runs in sorted(groups.items()):
        for run in RUNS:
            short=run.removeprefix("rfMRI_")
            p=runs.get(run)
            # Legacy REST1_LR AFNI volumes were stored at the root, while
            # the other three acquisitions have run-specific directories.
            # Only REST1_LR may use that root: never borrow its censor from
            # another acquisition. Prefer a run-specific path when present.
            candidates=[afni/short]
            if short=="REST1_LR":
                candidates.append(afni)
            def locate(name):
                return next((d/name for d in candidates if (d/name).is_file()),
                            candidates[0]/name)
            pre=locate(f"{sid}_Clean_{run}.nii.gz")
            censor=locate(f"motion_{sid}_censor.1D")
            start=stop=0
            status="missing_cleaned"
            if p:
                if not censor.is_file():
                    status="missing_censor"
                else:
                    try:
                        valid=read_censor(censor)
                        start,stop=longest_span(valid)
                        status="eligible" if stop-start>=min_frames else "short_uncensored_span"
                    except (OSError,ValueError):
                        status="invalid_censor"
            rows.append(dict(subject_id=sid,run_id=run,session=run.split("_")[1],
                phase_encoding=run.split("_")[2],cleaned_source=SOURCE,
                cleaned=str(p) if p else "",pre_rapidtide=str(pre) if pre.is_file() else "",
                censor=str(censor),span_start=start,span_stop=stop,span_frames=stop-start,
                minimum_span_frames=min_frames,status=status))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleaned-root",required=True)
    p.add_argument("--afni-root",required=True)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--min-frames",type=int,default=400)
    p.add_argument("--n-subjects",type=int,default=24)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=False)
    rows=inventory(a.cleaned_root,a.afni_root,a.min_frames)
    write_tsv(out/"inventory.tsv",rows)
    groups={}
    for r in rows:
        if r["status"]=="eligible":
            groups.setdefault(r["subject_id"],[]).append(r)
    eligible={s:rs for s,rs in groups.items() if len(rs)==4}
    cleaned_counts={r:sum(x["run_id"]==r and bool(x["cleaned"]) for x in rows) for r in RUNS}
    clean_groups={}
    for r in rows:
        if r["cleaned"]:clean_groups.setdefault(r["subject_id"],set()).add(r["run_id"])
    summary=dict(cleaned_runs=cleaned_counts,complete_cleaned_subjects=sum(len(v)==4 for v in clean_groups.values()),
        statuses={s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})},
        statuses_by_run={run:{s:sum(r["run_id"]==run and r["status"]==s for r in rows)
            for s in sorted({r["status"] for r in rows})} for run in RUNS},
        pre_rapidtide_companions_by_run={run:sum(r["run_id"]==run and bool(r["pre_rapidtide"]) for r in rows)
            for run in RUNS},
        eligible_four_run_subjects=len(eligible),minimum_uncensored_frames=a.min_frames,
        pre_rapidtide_companions=sum(bool(r["pre_rapidtide"]) for r in rows),requested_subjects=a.n_subjects)
    (out/"inventory_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    if not 1<=a.n_subjects<=len(eligible):
        raise SystemExit("Insufficient eligible subjects; no manifest emitted. Inspect censor-path and span counts.")
    selected=sorted(random.Random(a.seed).sample(sorted(eligible),a.n_subjects))
    write_tsv(out/"manifest.tsv",[r for s in selected for r in eligible[s]])
    print(f"Manifest: {len(selected)*4} eligible runs; image/header/ROI QC pending.")

if __name__=="__main__":main()
