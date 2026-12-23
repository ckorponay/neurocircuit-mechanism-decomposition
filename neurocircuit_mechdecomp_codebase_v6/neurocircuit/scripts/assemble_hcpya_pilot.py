"""Select complete TomMethod participants in manifest then reserve draw order."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from neurocircuit.scripts.hcpya_manifest import read_manifest
from neurocircuit.scripts.hcpya_tom_manifest import SOURCE


def assemble(primary, reserve, prepared, output, *, expected_primary, expected_reserve):
    """Require explicit incomplete task lists so unfinished jobs cannot change selection."""
    first, extra = map(read_manifest, (primary, reserve))
    prepared, output = map(Path, (prepared, output))
    if list(first[0]) != list(extra[0]):
        raise ValueError("Inconsistent manifest columns")
    if {r["subject_id"] for r in first} & {r["subject_id"] for r in extra}:
        raise ValueError("Duplicate participant across manifests")
    complete = []
    qc = {}
    counts = []
    for rows, expected in ((first, expected_primary), (extra, expected_reserve)):
        missing, groups = [], {}
        for i, row in enumerate(rows):
            if row["cleaned_source"] != SOURCE or row["status"] != "eligible":
                raise ValueError("Expected eligible TomMethod rows")
            sid = row["subject_id"]
            folder = prepared / (sid + "_" + row["run_id"])
            groups.setdefault(sid, [])
            if not (folder/"qc.json").exists():
                missing.append(i)
                continue
            for data in (folder/"clean.npz", folder/"clean/rshrf/hrf.npz"):
                if not data.is_file() or not data.stat().st_size:
                    raise ValueError(f"Incomplete prepared data at task {i}")
            meta = json.loads((folder/"qc.json").read_text())
            if (meta["cleaned_source"] != SOURCE or not meta["motion_censoring"]
                    or not .8 <= meta["minimum_coverage"] <= 1
                    or not meta["atlas_sha256"]
                    or meta["window_start"] != int(row["span_start"])
                    or meta["window_stop"] != int(row["span_stop"])
                    or meta["window_stop"] - meta["window_start"] < 400):
                raise ValueError(f"Unexpected QC or window at task {i}")
            qc[sid, row["run_id"]] = meta
            groups[sid].append(row)
        if missing != sorted(expected):
            raise ValueError(f"Missing tasks {missing} differ from expected {expected}")
        passed = [rs for rs in groups.values() if len(rs) == 4]
        complete.extend(passed)
        counts.append(len(passed))
    n = len(first)//4
    if len(complete) < n:
        raise ValueError("Insufficient complete subjects")
    selected = [r for group in complete[:n] for r in group]
    stats = [qc[r["subject_id"], r["run_id"]] for r in selected]
    if len({m["atlas_sha256"] for m in stats}) != 1:
        raise ValueError("Mixed atlas builds")
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(first[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(selected)
    return dict(primary_complete=counts[0], reserve_complete=counts[1],
                reserve_used=n-counts[0], participants=n, runs=len(selected),
                minimum_coverage=min(m["minimum_coverage"] for m in stats),
                low_event_rois=sum(m["low_event_rois"] for m in stats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("primary","reserve","prepared","output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--expected-primary", nargs="*", type=int, default=[])
    p.add_argument("--expected-reserve", nargs="*", type=int, default=[])
    print(json.dumps(assemble(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
