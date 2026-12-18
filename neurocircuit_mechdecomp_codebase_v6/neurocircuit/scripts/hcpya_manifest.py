"""Inventory existing MICKEY HCP-YA derivatives without reading image data.

A single explicitly chosen full-run cleaning pipeline, all four runs per
subject, paired FIX volumes. No downloading or processing at inventory time.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import random
import re

RUNS = tuple(f"rfMRI_REST{day}_{pe}" for day in (1, 2) for pe in ("LR", "RL"))
SOURCES = ("qunex_fix_rapidtide", "local_fix_slfo")


def inventory(qroot, fixroot, localroot, subjects=None):
    qroot, fixroot, localroot = map(Path, (qroot, fixroot, localroot))
    if subjects is None:
        subjects = sorted({p.name for root in (qroot, fixroot, localroot)
                           if root.is_dir() for p in root.iterdir()
                           if re.fullmatch(r"\d{6}", p.name) and p.is_dir()})
    subjects = sorted(set(subjects))
    if not subjects or any(not re.fullmatch(r"\d{6}", s) for s in subjects):
        raise ValueError("No valid six-digit HCP-YA IDs; check roots or subjects file")
    rows = []
    for sid in subjects:
        for run in RUNS:
            q = qroot/sid
            hcp = q/"hcp"/sid/"MNINonLinear"/"Results"/run
            base = fixroot/sid/"fixextended"/sid/"MNINonLinear"/"Results"/run
            fix = base/f"{run}_hp2000_clean.nii.gz"
            paths = {
                "qunex_fix_rapidtide": q/"fix_rapidtide"/run/f"{run}_hp2000_clean_rapidtide.nii.gz",
                "local_fix_slfo": localroot/sid/run/f"{run}_desc-lfofilterCleaned_bold.nii.gz",
            }
            def first(names):
                return str(next((p for p in names if p.is_file()), ""))
            for source, cleaned in paths.items():
                rows.append(dict(subject_id=sid, run_id=run, session=run.split("_")[1],
                    phase_encoding=run.split("_")[2], cleaned_source=source,
                    fix=str(fix), cleaned=str(cleaned),
                    brain_mask=first((hcp/"brainmask_fs.2.nii.gz", base/"brainmask_fs.2.nii.gz")),
                    motion_rms=first((hcp/"Movement_RelativeRMS.txt", base/"Movement_RelativeRMS.txt")),
                    fix_exists=int(fix.is_file()), cleaned_exists=int(cleaned.is_file())))
    return rows


def complete(rows, source):
    groups = {}
    for r in rows:
        if r["cleaned_source"] == source and r["fix_exists"] and r["cleaned_exists"]:
            groups.setdefault(r["subject_id"], []).append(r)
    return {s: rs for s, rs in groups.items() if set(r["run_id"] for r in rs) == set(RUNS) and len(rs)==4}


def write_tsv(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def read_manifest(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    pairs = [(r["subject_id"],r["run_id"]) for r in rows]
    if (not rows or len(set(pairs))!=len(pairs) or
        len({r["cleaned_source"] for r in rows})!=1 or
        any(not re.fullmatch(r"\d{6}",s) or run not in RUNS for s,run in pairs) or
        any({run for sid,run in pairs if sid==s} != set(RUNS) for s,_ in pairs)):
        raise ValueError("Manifest must describe complete unique four-run subjects from one pipeline")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qunex-root",required=True)
    p.add_argument("--fix-root",required=True)
    p.add_argument("--local-root",required=True)
    p.add_argument("--subjects-file")
    p.add_argument("--out-dir",required=True)
    p.add_argument("--cleaned-source",choices=SOURCES)
    p.add_argument("--n-subjects",type=int,default=24)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    out=Path(a.out_dir)
    out.mkdir(parents=True,exist_ok=False)
    subjects=Path(a.subjects_file).read_text().split() if a.subjects_file else None
    rows=inventory(a.qunex_root,a.fix_root,a.local_root,subjects)
    write_tsv(out/"inventory.tsv",rows)
    summary=dict(subjects=len({r["subject_id"] for r in rows}),
        fix_runs=sum(r["fix_exists"] for r in rows if r["cleaned_source"]==SOURCES[0]),
        cleaned_runs={s:sum(r["cleaned_exists"] for r in rows if r["cleaned_source"]==s) for s in SOURCES},
        complete_four_run_subjects={s:len(complete(rows,s)) for s in SOURCES},
        requested_source=a.cleaned_source,requested_subjects=a.n_subjects,seed=a.seed)
    (out/"inventory_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    if a.cleaned_source:
        candidates=complete(rows,a.cleaned_source)
        if not 1<=a.n_subjects<=len(candidates):
            raise SystemExit("Insufficient complete subjects; inspect inventory. No pilot manifest emitted.")
        selected=random.Random(a.seed).sample(sorted(candidates),a.n_subjects)
        write_tsv(out/"manifest.tsv",[r for sid in sorted(selected) for r in candidates[sid]])
        print(f"Manifest: {4*len(selected)} paired runs.")
    else:
        print("Inventory only. Choose a source and a new output directory to create a manifest.")

if __name__=="__main__": main()
