"""Fetch individual Open-fMIND runs via the documented Parquet index and byte ranges."""
from __future__ import annotations
from io import BytesIO
import gzip
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote

import numpy as np
from neurocircuit.atlas.public150 import order150, rois150
from neurocircuit.data.schema import TimeseriesRecord

REPO = "cbarbano/open-fmind"


def read_range(row, base, session):
    """Never silently download an entire shard when a server ignores Range."""
    shard = str(row["shard"])
    path = PurePosixPath(shard)
    if path.is_absolute() or ".." in path.parts or not shard.endswith(".tar"):
        raise ValueError("Invalid shard path")
    start, size = int(row["offset"]), int(row["size"])
    if start < 0 or not 0 < size <= 128 * 1024**2:
        raise ValueError("Invalid/oversized range")
    end = start + size - 1
    with session.get(base + "/" + quote(shard, safe="/"), headers={
             "Range": f"bytes={start}-{end}", "Accept-Encoding":"identity"},
             timeout=(30,120), stream=True) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
            raise RuntimeError("Server did not honor exact byte range; no full-shard fallback")
        data = response.raw.read(size + 1)
        if len(data) != size:
            raise ValueError("Truncated or oversized shard member")
        return data


def decode_member(data, meta):
    import nibabel as nib
    img = nib.Nifti1Image.from_bytes(gzip.decompress(data))
    a = img.get_fdata(dtype=np.float32)
    if a.ndim != 4 or a.shape[1:3] != (1,1):
        raise ValueError("Expected Open-fMIND [ROI,1,1,T] NIfTI")
    labels = meta["ROILabels"]
    if not isinstance(labels,list):
        raise ValueError("Expected explicit ROILabels list")
    if len(labels) == a.shape[0]+1 and str(labels[0]).lower() == "background":
        labels = labels[1:]
    if len(labels) != a.shape[0]:
        raise ValueError("ROILabels dimension mismatch")
    if int(meta.get("NVolumesRemoved",0)) != 0:
        raise ValueError("Scrubbed frames are not regular-time series; use quasiraw")
    return a[:,0,0,:], labels


def combine_run(cortex, tian, cortex_meta, tian_meta, *, dataset, sub, ses, key):
    x, cl = decode_member(cortex, cortex_meta)
    y, tl = decode_member(tian, tian_meta)
    tr = float(cortex_meta["RepetitionTime"])
    if not np.isfinite(tr) or tr <= 0 or not np.isclose(tr,float(tian_meta["RepetitionTime"])) or x.shape[1] != y.shape[1]:
        raise ValueError("Matched atlases disagree on TR or timepoints")
    i, j = order150(cl, tl)
    return TimeseriesRecord(str(sub),str(ses),str(key),str(dataset),tr,
        np.concatenate([x[i],y[j]]).astype(np.float32),[r.roi_id for r in rois150()],
        metadata={"source":"open-fmind","processing":"quasiraw","atlas":"public150",
                  "cortex_source":"schaefer100","subcortex_source":"tians3"})


def _run_key(row):
    return str(row["dataset"]), re.sub(r"_atlas-.*","",str(row["key"]))


def download_runs(out, *, max_runs=10, dataset=None, revision="main",
                  task_type="rest", index_path=None, confounds=False, motion_regress=False, max_fd_fraction=None):
    import pandas as pd
    import requests
    from huggingface_hub import HfApi, hf_hub_download, get_token
    from neurocircuit.data.public import save_run
    if max_runs < 1:
        raise ValueError("max_runs must be positive")
    token = get_token()
    # Pin all reads to a single dataset commit for reproducibility.
    commit = HfApi().dataset_info(REPO,revision=revision,token=token).sha
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{commit}"
    index_path = index_path or hf_hub_download(REPO,"index/quasiraw_timeseries.parquet",
                     repo_type="dataset",revision=commit,token=token)
    filters = [("atlas","in",["schaefer100","tians3"]),("task_type","==",task_type)]
    if dataset:
        filters.append(("dataset","==",dataset))
    idx = pd.read_parquet(index_path, filters=filters)
    by_run = {}
    for row in idx.to_dict("records"):
        if row["ext"] not in ("json","nii.gz"):
            continue
        run = by_run.setdefault(_run_key(row),{})
        k = (row["atlas"],row["ext"])
        if k in run:
            raise ValueError(f"Duplicate index member: {_run_key(row)} {k}")
        run[k] = row
    confound_rows = {}
    if confounds or motion_regress or max_fd_fraction is not None:
        cf_path=hf_hub_download(REPO,"index/quasiraw_confounds.parquet",
                                repo_type="dataset",revision=commit,token=token)
        cf=pd.read_parquet(cf_path)
        for row in cf.to_dict("records"):
            if row["ext"]!="tsv": continue
            k=(str(row["dataset"]),str(row["key"]).removesuffix("_desc-confounds_timeseries"))
            if k in confound_rows:
                raise ValueError(f"Ambiguous confound run key: {k}")
            confound_rows[k]=row
    wanted = {(a,e) for a in ("schaefer100","tians3") for e in ("json","nii.gz")}
    # Prefer distinct participants before adding repeated runs.
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    records, seen = [], set()
    with requests.Session() as session:
        if token:
            session.headers.update({"Authorization":f"Bearer {token}"})
        for (ds,key), rows in sorted(by_run.items()):
            if not wanted <= rows.keys():
                continue
            row = rows["schaefer100","json"]
            subject = (ds,str(row["sub"]))
            if subject in seen:
                continue
            cm = json.loads(read_range(row,base,session))
            tm = json.loads(read_range(rows["tians3","json"],base,session))
            rec = combine_run(read_range(rows["schaefer100","nii.gz"],base,session),
                              read_range(rows["tians3","nii.gz"],base,session), cm,tm,
                              dataset=ds,sub=row["sub"],ses=row["ses"],key=key)
            confound_bytes=None
            if confound_rows or confounds or motion_regress or max_fd_fraction is not None:
                if (ds,key) not in confound_rows:
                    print(f"Skipping {ds}/{key}: no exact matching confounds")
                    continue
                from neurocircuit.data.public import motion_qc
                confound_bytes=read_range(confound_rows[ds,key],base,session)
                table=pd.read_csv(BytesIO(confound_bytes),sep="\t",na_values=["n/a"])
                try:
                    rec=motion_qc(rec,table,regress=motion_regress,max_fd_fraction=max_fd_fraction)
                except ValueError as exc:
                    print(f"Skipping {ds}/{key}: {exc}")
                    continue
            rec.metadata["dataset_revision"] = commit
            # Paths are local monotonic IDs, never user-supplied filename components.
            path = out / f"run-{len(records):05d}.npz"
            if path.exists():
                raise FileExistsError(f"Use a fresh output directory: {path}")
            save_run(path,rec)
            if confound_bytes is not None:
                path.with_suffix(".confounds.tsv").write_bytes(confound_bytes)
            records.append(path)
            seen.add(subject)
            print(f"Downloaded {ds} / {row['sub']} ({len(records)}/{max_runs})",flush=True)
            if len(records) >= max_runs:
                break
    if len(records) < max_runs:
        print(f"Only {len(records)} complete distinct-participant pairs available")
    if not records:
        raise ValueError("No complete matched Open-fMIND runs")
    return records
