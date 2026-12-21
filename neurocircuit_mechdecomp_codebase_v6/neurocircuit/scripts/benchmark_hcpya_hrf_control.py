"""Matched prefix-forecast control: independent latent AR(1) + regional HRF.

Use the train-only spectral AR/variance initialization saved by the group
neural fit, not its learned circuit, final Q/R, or held-out outcomes.
Compare the exact same forecast windows, source-session HRF transfers,
and observed target values as the existing HCP-YA repeat benchmark.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from neurocircuit.utils.independent_hrf import forecast


def compare(checkpoint, forecast_csv, out, *, forecast_frames=16, threads=4):
    import torch
    from neurocircuit.data.public import contiguous_window
    from neurocircuit.scripts.benchmark_empirical import atlas_spec, load_records, _norm, _np

    if min(forecast_frames, threads) < 1:
        raise ValueError("Invalid horizon or thread count")
    torch.set_num_threads(threads)
    # Only load the trusted local group checkpoint.
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
    if (cfg["atlas"] != "cbgtc_v1" or cfg["mode"] != "neural"
            or cfg["architecture"] != "persistent"
            or not cfg.get("noise_calibration")):
        raise ValueError("Expected calibrated persistent HCP-YA neural group checkpoint")
    forecast_csv = Path(forecast_csv)
    repeat_cfg = json.loads((forecast_csv.parent/"config.json").read_text())
    if (Path(repeat_cfg["checkpoint"]).resolve() != Path(checkpoint).resolve()
            or repeat_cfg["mode"] != "neural"
            or int(repeat_cfg["forecast_frames"]) != forecast_frames):
        raise ValueError("Repeat configuration does not match requested checkpoint/horizon")
    if len(cfg["paths"]) != len(cfg["splits"]):
        raise ValueError("Checkpoint path/split mismatch")
    cal = cfg["noise_calibration"]
    ids = cfg["roi_ids"]
    rois, _ = atlas_spec("cbgtc_v1")
    if [r.roi_id for r in rois] != ids:
        raise ValueError("Checkpoint atlas order mismatch")
    st = [i for i, r in enumerate(rois) if r.group == "S"]
    rho, q, r = (np.asarray(cal[name], dtype=np.float64) for name in
                 ("spectral_rho", "initial_process_var", "initial_observation_var"))
    splits = [s for s in cfg["splits"] if s != "train"]
    paths = [Path(p) for p, s in zip(cfg["paths"], cfg["splits"]) if s != "train"]
    records, hrs = load_records(paths, "neural", ids)
    tr = records[0].tr_seconds
    if any(not np.isclose(rec.tr_seconds, tr) for rec in records):
        raise ValueError("TR mismatch")
    burn = max(4, int(np.ceil(6/tr)))
    windows = [contiguous_window(rec, cfg["max_frames"], max(48,burn+10)) for rec in records]
    raw = [torch.tensor(rec.timeseries[:, w])[None] for rec, w in zip(records, windows)]
    expected = {}
    for split in ("validation", "test"):
        for sid in sorted({rec.subject_id for rec, s in zip(records, splits) if s == split}):
            days = {day: [i for i, (rec,s) in enumerate(zip(records,splits))
                         if s == split and rec.subject_id == sid and rec.visit_id == day]
                    for day in ("REST1","REST2")}
            if any(len(v) != 2 for v in days.values()):
                raise ValueError("Expected four runs per held-out subject")
            for day, src in days.items():
                h = torch.stack([hrs[i] for i in src]).mean(0)
                h = h / h.abs().sum(1,keepdim=True).clamp_min(1e-8)
                if (h.abs().sum(1) < .99).any():
                    raise ValueError("Degenerate transferred HRF")
                for i in days["REST2" if day == "REST1" else "REST1"]:
                    for anchor in sorted({raw[i].shape[-1]//2, raw[i].shape[-1]*3//4}):
                        if anchor <= burn or anchor+forecast_frames > raw[i].shape[-1]:
                            continue
                        key = (split, sid, day, records[i].run_id, anchor)
                        if key in expected:
                            raise ValueError("Duplicate expected forecast")
                        expected[key] = (i, _np(h))
    if not expected:
        raise ValueError("No complete held-out forecast windows")
    with forecast_csv.open() as f:
        existing = list(csv.DictReader(f))
    def key(row):
        return (row["split"], row["subject"], row["source_session"],
                row["target_run"], int(row["anchor"]))
    if len(existing) != len(expected) or {key(row) for row in existing} != set(expected):
        raise ValueError("Forecast CSV does not match checkpoint's held-out windows exactly")
    scores = []
    for row in existing:
        k = key(row)
        if not np.isclose(float(row["horizon_seconds"]), tr*forecast_frames):
            raise ValueError("Forecast horizon mismatch")
        i, h = expected[k]
        a = k[-1]
        z = _np(_norm(raw[i], a)[0]).astype(np.float64)
        pred = forecast(z[:, :a], h, rho, q, r, forecast_frames)
        error = (pred-z[:, a:a+forecast_frames])**2
        measures = dict(hrf_ar_mse=float(error.mean()),
                        striatum_hrf_ar_mse=float(error[st].mean()))
        for name in ("ar_mse","group_mse","individual_mse","striatum_ar_mse",
                     "striatum_group_mse","striatum_individual_mse"):
            measures[name] = float(row[name])
        if not np.isfinite(list(measures.values())).all():
            raise ValueError("Nonfinite comparison score")
        scores.append((k[0], k[1], measures))
    # Aggregate subject means, not individual observations. No participant IDs.
    summary = []
    for scope in ("validation","test","pooled"):
        selected = [s for s in scores if scope=="pooled" or s[0]==scope]
        by_subject = {}
        for _, sid, measures in selected:
            by_subject.setdefault(sid, []).append(measures)
        if not by_subject:
            continue
        m = {name: float(np.mean([np.mean([row[name] for row in rs])
                                  for rs in by_subject.values()]))
             for name in selected[0][2]}
        summary.append(dict(split=scope,n_subjects=len(by_subject),
                            n_forecasts=len(selected),**m))
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out/"config.json").write_text(json.dumps(dict(
        control="independent_stationary_latent_ar1_fixed_hrf",
        parameters="train_only_spectral_initialization",
        source_hrf_transfer=True, forecast_frames=forecast_frames,
        retrospective_preprocessing=True, matched_forecasts=len(scores),
        aggregate="subject_mean", no_subject_identifiers=True,
        interpretation="exploratory; not a matched full-optimization anatomical ablation"
    ),indent=2)+"\n")
    for row in summary:
        print(row,flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--forecast", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--forecast-frames", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    compare(a.checkpoint,a.forecast,a.out_dir,forecast_frames=a.forecast_frames,
            threads=a.threads)


if __name__ == "__main__":
    main()
