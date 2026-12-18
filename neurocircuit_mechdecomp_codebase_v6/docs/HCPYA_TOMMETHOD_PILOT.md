# Legacy HCP-YA TomMethod + RIPTiDe feasibility pilot

Separate from the primary unsmoothed CBGTC experiment in
[HCPYA_REPEAT_VALIDATION.md](HCPYA_REPEAT_VALIDATION.md). Reuse existing
full-run legacy AFNI + RIPTiDe **non-FIX** volumes, not the task or quartered
volumes. No new voxelwise RAPIDTIDE, and no downloading subject data.

Legacy inputs were bandpassed to 0.01–0.1 Hz, spatially smoothed (6 mm),
motion-regressed, detrended and censored with AFNI `-cenmode ZERO` before
RIPTiDe. These operations may reduce pathway specificity and lag
identifiability; this is an execution/repeatability pilot, not the final
mechanistic validation dataset. Correlated errors, smoothing and retrospective
full-run preprocessing are not modeled by the simple observation likelihood.

## 1. Inventory and selection

Use the local approved derivative directory and the corresponding AFNI
pre-RIPTiDe directory. The expected paths are:

* `CLEANED_ROOT/REST1_LR/rapidtide_SUBJECT_REST1_LR_desc-lfofilterCleaned_bold.nii.gz`
* `AFNI_ROOT/REST1_LR/motion_SUBJECT_censor.1D` (one 0/1 per original TR)
* Optional companion `AFNI_ROOT/REST1_LR/SUBJECT_Clean_rfMRI_REST1_LR.nii.gz`

REST1_LR also supports the historical root-level AFNI layout, e.g.
`AFNI_ROOT/SUBJECT_Clean_rfMRI_REST1_LR.nii.gz` and, if present,
`AFNI_ROOT/motion_SUBJECT_censor.1D`. The root-level fallback is **only** for REST1_LR.
Run-specific files take precedence; root censor names are not assumed to belong to other runs.
Other REST runs follow the usual subdirectory convention. Verify the provenance and
affine of all images on the real cluster. From the inner codebase:

```bash
python3 -m neurocircuit.scripts.hcpya_tom_manifest \
  --cleaned-root "$CLEANED_ROOT" --afni-root "$AFNI_ROOT" \
  --min-frames 400 --n-subjects 24 --seed 0 \
  --out-dir "$PROJECT/tom_pilot"
```

Only subjects whose four runs each have a valid 1200-entry censor vector
and at least 400 contiguous retained frames after the initial 20 frames
are selected. Absent censor vectors are not treated as all-valid. Counts
distinguish missing derivative files, missing/invalid censor vectors and
insufficient contiguous coverage. File inventory does not establish image QC.
If unexpected censor paths/lengths occur, resolve provenance before fitting.

## 2. Preparation

Build the existing 164-region atlas and private environment with the
headless precleaned profile (no RAPIDTIDE/Qt reinstall):

```bash
bash scripts/setup_nmd.sh --precleaned --venv "$PROJECT/.venv"
```

Proceed only after setup and atlas checks succeed. Use separate output directories to avoid conflating FIX and
TomMethod preprocessing. Start with four subjects (16 runs):

```bash
mkdir -p "$PROJECT/logs"
head -n 17 "$PROJECT/tom_pilot/manifest.tsv" > "$PROJECT/tom_pilot/smoke.tsv"
sbatch --array=0-15%4 --output="$PROJECT/logs/tom_prep_%A_%a.log" \
  scripts/slurm_hcpya_prepare.sh "$PROJECT" "$PROJECT/tom_pilot/smoke.tsv" \
  "$PROJECT/prepared_tom"
```

For each run, the job verifies the original binary censor vector matches
the manifest, extracts its longest contiguous uncensored interval (not a
concatenation of separate valid segments) after dropping first 20 frames,
checks 1200-frame source geometry/TR and all 164 parcel coverage; it fits rsHRF
to this same contiguous record. A pre-RIPTiDe AFNI companion, when available,
is extracted on identical voxels. Otherwise only cleaned BOLD is extracted.
The interval's original zero-based start and exclusive stop, censor hash,
source preprocessing and companion availability are written to QC metadata.
It does not inspect censored observations or interpret repaired zero values.
This does not undo effects of full-run preprocessing across censored gaps.
The selected start can differ across runs; scan-time/arousal drift must be
controlled or evaluated with matched fixed-time windows before inference.
A run failing a small-nucleus coverage criterion or HRF QC is an explicit
failure; do not silently omit parcels or forcibly resample the atlas.

Run short execution checks after all smoke preparations succeed:

```bash
for MODE in bold neural; do
  sbatch --output="$PROJECT/logs/tom_fit_%j.log" \
    scripts/slurm_hcpya_fit.sh "$PROJECT" "$PROJECT/tom_pilot/smoke.tsv" \
    "$PROJECT/results/tom_smoke_$MODE" "$MODE" 12 4 20 160 "$PROJECT/prepared_tom"
done
```

Expand only after QC. The 24-subject pilot should use a common 400-frame
contiguous interval per model fit; rsHRF can use the longer contiguous
interval. Longer-term comparisons should use identical scan-time windows and voxel
coverage on matched minimally preprocessed + RIPTiDe / FIX + RIPTiDe inputs.
No results from different preprocessing streams should be pooled,
and subject-family splits, motion eligibility and held-out validation must
be addressed before generalizable inference. The original censoring,
smoothing and narrow bandpass limit mechanistic interpretations even when
the model successfully executes. Never upload subject-level results to GitHub.
