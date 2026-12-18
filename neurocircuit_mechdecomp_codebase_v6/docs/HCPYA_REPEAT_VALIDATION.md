# HCP-YA repeat-acquisition feasibility pilot (experimental V4)

For the separate legacy smoothed non-FIX RIPTiDe pilot, see [TomMethod feasibility](HCPYA_TOMMETHOD_PILOT.md).

This is an HCP-YA volumetric workflow, using the fixed 164-node CBGTC atlas,
core routing/dynamics masks, and the existing persistent kernel model.
It does not rerun voxelwise RAPIDTIDE or learn a new atlas. It compares
persistent dynamics on cleaned BOLD with the calibrated joint neural
inference model, on the same subjects and observations. No changes to
public150, V3.5, production defaults, or signed/third-region model work.

## 1. Check the local data before installing or submitting jobs

Work in a private approved HCP project directory. Set absolute local paths
for these three roots and select the existing derivative pipeline after
inspecting counts. The inventory looks for:

* FIX: `FIX_ROOT/SUBJECT/fixextended/SUBJECT/MNINonLinear/Results/RUN/RUN_hp2000_clean.nii.gz`
* Qunex full-run FIX+RAPIDTIDE: `QUNEX_ROOT/SUBJECT/fix_rapidtide/RUN/RUN_hp2000_clean_rapidtide.nii.gz`
* Alternative full-run FIX+sLFO: `LOCAL_ROOT/SUBJECT/RUN/RUN_desc-lfofilterCleaned_bold.nii.gz`

Only use an alternative if its provenance confirms full-run FIX+sLFO
cleaning. Never mix the two pipelines silently; don't substitute quartered
or uncleaned runs. Inventory checks filenames only, not image validity.

Run from the inner codebase directory (no extra packages needed yet):

```bash
python3 -m neurocircuit.scripts.hcpya_manifest \
  --qunex-root "$QUNEX_ROOT" --fix-root "$FIX_ROOT" --local-root "$LOCAL_ROOT" \
  --out-dir "$PROJECT/inventory"
```

Then select one source, with a new output directory:

```bash
python3 -m neurocircuit.scripts.hcpya_manifest \
  --qunex-root "$QUNEX_ROOT" --fix-root "$FIX_ROOT" --local-root "$LOCAL_ROOT" \
  --cleaned-source qunex_fix_rapidtide --n-subjects 24 --seed 0 \
  --out-dir "$PROJECT/pilot"
```

Use `--cleaned-source local_fix_slfo` for the alternative. Optionally
provide an authorized list of six-digit subjects with `--subjects-file`.
If access/mount/path differs, inspect the inventory and correct roots;
do not download new data merely because a path failed. All four runs
(REST1 LR/RL and REST2 LR/RL) are required for each subject.

## 2. Create a private environment and build the atlas

For a checkout at `$PROJECT/repository` and Python 3.11 available as
`$BASE_PY` (absolute path):

```bash
bash scripts/setup_nmd.sh --precleaned --python "$BASE_PY" --venv "$PROJECT/.venv"
mkdir -p "$PROJECT/logs"
```

Run install/atlas build where cluster policy permits. The headless profile installs rsHRF and the atlas, not RAPIDTIDE; these inputs are already denoised.
If external downloads are blocked, use an approved transfer of the verified
atlas or resolve package access before proceeding.

## 3. Four-subject / sixteen-run end-to-end smoke test

The smoke manifest is a subset of the 24-subject pilot, not a separate
sample. Three distinct subjects are required even for training code.
Use the following Slurm submission examples from the inner codebase:

```bash
head -n 17 "$PROJECT/pilot/manifest.tsv" > "$PROJECT/pilot/smoke.tsv"
sbatch --array=0-15%4 --output="$PROJECT/logs/prep_%A_%a.log" \
  scripts/slurm_hcpya_prepare.sh "$PROJECT" "$PROJECT/pilot/smoke.tsv"
```

Each task checks both images are 1200 frames, TR 0.72 seconds, the same
2-mm grid as the CBGTC atlas, and uses the identical voxel subset in both
images (finite, nonconstant across the retained contiguous frames and in
the optional run brain mask). The first 20 frames are removed. All 164
parcels must have at least 80% common coverage and three voxels. Especially
inspect VTA, STN, SNc/SNr and ventral pallidum; 2-mm VTA contains only four
atlas voxels per side. No silent ROI omission, arbitrary resampling,
censor-and-concatenate or fallback to CIFTI. HCP relative RMS is recorded if
available; it is not FD, and no motion threshold is imposed in the first
smoke test. Inspect coverage, motion, HRF event count and fit/solver QC
before enlarging the cohort. Any failed task is an explicit failure;
completed result directories are not overwritten.

After the smoke prep finishes successfully:

```bash
for MODE in bold neural; do
  sbatch --output="$PROJECT/logs/fit_%j.log" \
    scripts/slurm_hcpya_fit.sh "$PROJECT" "$PROJECT/pilot/smoke.tsv" \
    "$PROJECT/results/smoke_$MODE" "$MODE" 12 4 20 160
done
```

This deliberately undertrained, small smoke check is for execution, runtime
and numerical QC only; ICC/identification from tiny held-out splits is not
interpretable. The resource requests are starting estimates; adjust Slurm
partition/account/time from local policy and observed runtime.

## 4. Expand to all 24 subjects (96 runs) only after smoke QC

```bash
{ head -n 1 "$PROJECT/pilot/manifest.tsv"; tail -n +18 "$PROJECT/pilot/manifest.tsv"; } \
  > "$PROJECT/pilot/remaining.tsv"
sbatch --array=0-79%4 --output="$PROJECT/logs/prep_%A_%a.log" \
  scripts/slurm_hcpya_prepare.sh "$PROJECT" "$PROJECT/pilot/remaining.tsv"
```

After all 96 prepared successfully, run group and repeat fits separately
for cleaned BOLD and neural observations:

```bash
for MODE in bold neural; do
  sbatch --output="$PROJECT/logs/fit_%j.log" \
    scripts/slurm_hcpya_fit.sh "$PROJECT" "$PROJECT/pilot/manifest.tsv" \
    "$PROJECT/results/pilot_$MODE" "$MODE" 180 80 100 400
done
```

Group fits use the same deterministic subject split, 400 contiguous retained
frames per run, a train-only spectral Q/R estimate for neural mode, and
a baseline companion radius limit of 0.98. Group fitting uses an existing
exploratory estimator, not a validated biological inverse. Within each held-out
subject, start twice from the same group checkpoint, separately adapt REST1
LR/RL and REST2 LR/RL, then transfer the model to the other session. Neural
forecasts use the mean source-session normalized HRF, not the target's
full-run HRF. Observation normalization and latent inference for each target
forecast use only the available prefix; future targets are scored over
16 frames (11.52 s). Full-run preprocessed derivatives are retrospective
and rsHRF estimation uses the whole source session run. Do not call this
online forecasting. Training and adaptation budget is an initial pilot,
not an optimized schedule; confirm convergence before interpreting parameters.

## 5. Read results

* `group/config.json`: split assignment, masks in checkpoint, optimization,
  training-only spectral calibration, and solver history.
* `repeat/forecast.csv`: group vs individualized conditional BOLD
  prediction, persistence and train-only AR, and striatal-specific scores.
* `repeat/reliability.csv`: same-subject vs other-subject correlations and
  identification from train-reference-centered profiles, median edgewise/
  featurewise ICC(A,1) (absolute agreement, single measurement).
* `repeat/profiles.csv`: adaptation loss, companion radius and solver QC.
* `repeat/feature_index.npz`: explicit ROI, pathway, recurrent, FC and lag-anchor index mapping.
* `repeat/*_icc.npz`: feature ICC and retained-feature mask. Undefined lag
  for absent effective pathways is excluded, including baseline absent
  pathways; counts are reported. Effective mass is the summed continuous
  input coefficient, not a synaptic efficacy claim. Recurrent A is continuous.
* FC (Pearson) is a repeat-run empirical baseline. Independent session
  approximate Q/R spectral estimates and normalized HRFs are diagnostics,
  not calibrated independent noise measurements. All fits use train-only Q/R.

The pilot uses subject-level separation **not family-level separation**:
HCP-YA relatives can cross splits. Family-level grouping, motion/coverage
eligibility, scan-order/phase-encoding QC, adequate held-out sample and
preregistered evaluation are needed before confirmatory use. Four runs
per subject are not four independent people. Don't evaluate model variants
on the test set and then select the winner. Reliable coefficients or improved
prediction do not validate causal physiological decomposition. Report
uncertainty across subjects and seeds, and run signed/transmission and HRF
identifiability tests separately. Third-region gating is left available in
V4 but is not enabled in this first persistent-circuit pilot.

To print a participant-level aggregated comparison without identifiers
(after reviewing local data-sharing rules):

```bash
python -m neurocircuit.scripts.benchmark_hcpya_repeat summarize \
  --repeat-dir "$PROJECT/results/pilot_neural/repeat"
```

Aggregate comparisons average over runs/anchors within each subject first;
groups with fewer than three subjects are suppressed from interpretation.
Before generalizable conclusions, expand held-out numbers and use family splits.

All manifests, logs, raw and derived HCP subject records, checkpoints and
per-subject metrics stay in the private approved project directory; do not
upload them to the GitHub repository. Only permitted aggregate results should
be shared outside that environment.
