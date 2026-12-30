# v3.5: public-data student workflow

This is an exploratory workflow, not a validated neural measurement. It retains
the v3.4 HCP/UKB/PDC/CAN-BIND code and the canonical 164-region atlas. It adds
a separate public-data atlas and a runnable subject-held-out training driver.

## 1. Install

From the repository's `neurocircuit_mechdecomp_codebase_v6` directory:

```bash
bash scripts/setup_nmd.sh --full --public-data --skip-atlas
source .venv/bin/activate
```

For BOLD-only experiments, `--model-only --public-data` suffices. The 164-region
volumetric workflow requires the HCP-space atlas:
`bash scripts/setup_nmd.sh --full --public-data` (or build it separately with
`bash scripts/build_cbgtc_v1_hcp.sh`). Use a fresh output directory for each
experiment. All public data and results should remain local, not in Git.
The example notebook is `examples/public_data_student.ipynb`.

## 2. First confirm the training environment

```bash
python -m neurocircuit.scripts.public_demo --out-dir public_runs/synthetic
python -m neurocircuit.scripts.train_public \
  --runs public_runs/synthetic --out-dir public_results/synthetic \
  --mode bold --epochs 1 --max-frames 40
```

This creates four synthetic participants and runs a small optimization and
held-out evaluation. It does NOT demonstrate neural recovery. Inspect
`public_results/synthetic/metrics.json` for each subject's split, window, TR,
one-step BOLD MSE, persistence MSE, and train-fitted diagonal AR(1) MSE (where
a training run has the same TR).

## 3. Open-fMIND (Hugging Face)

Dataset: https://huggingface.co/datasets/cbarbano/open-fmind .
Read its data card, access requirements and dataset-specific licenses. If access
is gated, accept the conditions on Hugging Face and authenticate locally with
`hf auth login` (never paste your token into code, chat or Git). The download
driver uses the documented index and exact HTTP byte ranges rather than
downloading all the large tar shards. The index itself must be downloaded once.
Download only ten resting-state participants to start:

```bash
python -m neurocircuit.scripts.prepare_public openfmind \
  --out-dir public_runs/openfmind --max-runs 10 \
  --confounds --motion-regress --max-fd-fraction 0.2
```

Optionally add `--dataset dsXXXXXX` to restrict to a single OpenNeuro source
dataset (use its actual dataset ID). The loader pins the resolved dataset commit,
matches Schaefer100 and Tian S3 by dataset and full run key, and verifies
sidecar TR, timepoints, and ROI names before combining. The matched confound TSV
is saved alongside each run when requested. Motion regression removes the
six rigid-body motion parameters, derivatives and squares (24 columns) but
preserves all timepoints and ROI means; the FD threshold excludes high-motion
*runs*, never deletes timepoints. No global, WM or CSF regression, scrubbing or
temporal filtering is silently performed. Omit motion regression for a raw
quasiraw pilot; interpret uncorrected BOLD accordingly.

The 150-region graph contains 100 Schaefer 7-network parcels, 20 striatal,
14 thalamic, 8 hippocampal, 4 amygdala, and 4 Tian pallidal parcels. It
deliberately distinguishes Tian anterior/posterior GP from CIT168 GPe/GPi.
Pallidum-mediated routes are coarse hypotheses; hyperdirect, substantia nigra,
VTA, STN and ventral pallidum mechanisms cannot be resolved with this atlas.
The primary 164-region graph is unchanged. Both graphs keep cortical
within-network dynamics and low-rank cortical propagation separate from the
core routing head. In BOLD mode `train_public` also adds the 642 pairs of
distinct regions inside one subcortical structure (striatum, thalamus,
hippocampus, amygdala or pallidum, across hemispheres) to the public150
dynamics mask, not the routing mask; `--no-within-subcortical-edges` removes
them.

Only the **quasiraw** corpus is ingested. The preproc corpus can delete frames;
a shortened series cannot be treated as regularly sampled without the original
frame indices. Even when the central timepoints match, the independently
parcellated atlas arrays may differ in registration or coverage from our
custom 164-region non-overlapping volume; never pool the two schemas.

Some acquisitions retain the non-steady-state (T1 equilibration) first volume,
whose intensity can exceed the rest of the run by tens of standard deviations.
Because each run is z-scored over its selected segment, one such frame inflates
the denominator and deflates every variance-scaled metric. Pass
`--drop-initial-frames N` (default 0) to exclude leading frames from both the
window and the rescaling; only leading frames are removed, so the retained
segment stays regularly sampled and no interior frame is censored. The artifact
is acquisition-specific rather than universal — inspect the first frames of a
new dataset before choosing N.

```bash
python -m neurocircuit.scripts.train_public \
  --runs public_runs/openfmind --out-dir public_results/openfmind_bold \
  --atlas public150 --mode bold
```

**BOLD mode** learns retrospective one-step BOLD dynamics (not neural activity).
For a fixed participant-level split the model is updated only on training
subjects; held-out runs are evaluated after training. All runs of a
dataset/subject stay together. The run is passed individually at its native TR
and native length, using a bounded longest contiguous valid segment; there is
no implicit resampling, padding across subjects, or concatenation of censored
frames. Different datasets can reuse subject identifiers; cross-dataset
duplicate participants must be checked independently. Offline preprocessing
and within-run z-scoring use the whole selected segment, so this is not a
prospective real-time forecasting test. Three linear baselines are fitted on
training runs: a diagonal AR(1) at each TR, and two ridge VAR(1) models in which
every region's previous frame predicts each region, one fitted per TR and one
pooled over TRs. Every method is scored on the same frames of each run. Metrics
are per run; `summary` in `metrics.json` (also printed) gives validation and
test means and the model's skill against each baseline, over runs where every
baseline exists. Validation runs never update any weights, but they do choose
the saved epoch (below) and the VAR ridge strengths, so judge the model on test
runs. Choose any other hyperparameters on validation only. AR(1) alone is a low
bar: in the Open-fMIND evaluation the pooled ridge VAR(1) was 4.1% better than
AR(1) and 0.4% better than the trained model.

**Training defaults.** BOLD mode trains with Adam at lr 1e-3 on each run's
whole retained segment for up to 50 epochs. After each epoch it scores the
validation runs, and it saves the epoch with the lowest mean validation
one-step MSE (`validation_mse` and `selected_epoch` in `metrics.json`). In a
five-fold participant cross-validation on 120 Open-fMIND participants (six
sites, first 3 frames dropped), lr 1e-3 with this epoch selection gave 3.4%
lower held-out MSE than the train-fitted AR(1) on 128-frame windows. Adding
the within-subcortical edges (above) raised that to 3.7%, mostly in striatum.
Training on whole runs instead of 128-frame windows then lowered held-out MSE
on whole runs by a further 1.0% (lower on 77% of participants), and the best
epochs moved to about 36-39, hence the 50-epoch cap. A default run on 60 participants takes about 14 minutes on two CPU threads. The
earlier defaults (lr 1e-4, 2 epochs, 128 frames, no within-subcortical edges)
left the weights close to their initialization and were 0.5% worse than
AR(1). To reproduce a run made with the earlier defaults, pass `--lr 1e-4
--epochs 2 --max-frames 128 --no-select-best-epoch
--no-within-subcortical-edges`. Neural mode keeps lr 1e-4, 2 epochs, 128
frames, the last epoch and the original masks: these settings are untested
there, and every neural-mode epoch also runs E-step inference.

**Optional global component.** `--global-low-rank-rank K` adds a learned rank-K
term over all regions to the SSM dynamics, like the cortical low-rank block but
across the whole graph. It starts as the global mean with zero gain, so the
initial model is unchanged. It is off by default. In the same cross-validation,
ranks 1 and 3 changed held-out MSE by less than 0.1%. The Transformer routing
still added 1.2% on top of it, yet the routed drive remained almost one shared
signal (its first component carried 92% of the drive's variance), so read
routing weights as region-specific influence with caution.

## 4. Optional parcel-level RAPIDTIDE and rsHRF

For the pre-parcellated corpus, the native RAPIDTIDE text input supports
channels. We write [T,R] whitespace-delimited text and supply the actual
TR via `--datatstep`. Spatial smoothing and despeckling are explicitly off
(no voxel neighborhoods). The regression uses a parcel-derived probe rather
than a voxel-weighted global probe. Within-parcel vascular heterogeneity is
lost, and the mixture of cortical and subcortical parcels influences the probe.
This is an **experimental sensitivity analysis**, not a replacement for
voxelwise RAPIDTIDE in the primary scientific analyses.

```bash
python -m neurocircuit.scripts.prepare_parcel_hemodynamics \
  --runs public_runs/openfmind --out-dir public_runs/openfmind_hemo \
  --rshrf --nprocs 1
```

Outputs retain the native RAPIDTIDE files, including the refined probe,
per-parcel fitted delays, coefficients, R², fit masks, cleaned time series,
and a portable `vascular_qc.npz`. Review fit fraction, lag distributions and
residual variance before interpreting the outputs. Failed fits are not
silently reclassified as valid vascular estimates. If rsHRF fails or a parcel
has no estimated events/nonzero kernel, processing stops (inspect its output).
A run must have regular original timing, at least 120 seconds, and nonconstant
parcels. Use a high-quality run for a first test.

rsHRF 1.7 estimates canon2dd HRFs from vascular-cleaned parcel BOLD, returns
microtime kernels, and the adapter samples them at TR intervals starting at
zero. HRF shapes are normalized to unit L1; their estimated amplitude is
retained as a proxy, not treated as calibrated physiological gain. This
workflow deliberately uses cleaned BOLD as the observation and no additional
systemic subtraction. It is not the same as the main explicit vascular
observation model with independently supplied fixed systemic inputs.

```bash
python -m neurocircuit.scripts.train_public \
  --runs public_runs/openfmind_hemo --out-dir public_results/openfmind_neural \
  --atlas public150 --mode neural --epochs 2 --map-steps 50 --outer-steps 2
```

**Neural mode** now connects existing model components: alternating inference
with fixed local HRF shape on vascular-cleaned observations (E-step), followed
by an M-step updating the Transformer and SSM on training participants'
inferred states. On held-out participants it infers states with frozen
weights; reports latent dynamics residual and vascular-cleaned BOLD
reconstruction error, not neural ground truth. It exports x_hat, A_d, B_d and
routing/lag summaries per run. These parameters require synthetic recovery,
repeatability and task/perturbation validation before mechanistic interpretation.
Neural mode uses short pilot defaults (6-second lag window, 128 frames, 24 model
dimensions); grant-scale configuration and physiologically validated windows
should be chosen separately. `--max-frames 0` keeps the whole run. Initial HRF
convolution uses zero prehistory and may have edge bias; inspect boundary
sensitivity.

## 5. OpenNeuro volumetric workflow

OpenNeuro (https://openneuro.org/) supplies BIDS datasets. Many contain *raw*
BOLD only. Preprocess with fMRIPrep or obtain existing preprocessed derivatives.
For the canonical 164-region atlas built by NMD, select fMRIPrep output space
MNI152NLin6Asym, ideally 2 mm. A BIDS derivative in MNI152NLin2009cAsym
is not interchangeable even if the dimensions happen to match. Use an atlas
actually defined in that space or rerun fMRIPrep in the correct space;
resampling within one template does not transform between templates.

```bash
python -m neurocircuit.scripts.prepare_public bids \
  --derivatives /path/to/fmriprep \
  --atlas atlases/cbgtc_v1/cbgtc_v1_MNI152NLin6Asym_dseg.nii.gz \
  --roi-map atlases/cbgtc_v1/cbgtc_v1_labels.tsv \
  --space MNI152NLin6Asym --dataset dsXXXXXX --task rest \
  --out-dir public_runs/openneuro --max-runs 10
python -m neurocircuit.scripts.train_public --runs public_runs/openneuro \
  --out-dir public_results/openneuro_bold --mode bold --atlas cbgtc_v1
```

**public150 from fMRIPrep derivatives.** Open-fMIND supplies public150 only as
already averaged parcel series. To extract the same 150 regions from voxelwise
derivatives in fMRIPrep's default template, build the label image once with
`bash scripts/build_public150_fmriprep.sh`. It downloads checksum-verified
TemplateFlow Schaefer2018 and Tian S3 files that are defined in
MNI152NLin2009cAsym, so nothing is warped between templates. Then run:

```bash
python -m neurocircuit.scripts.prepare_public bids \
  --derivatives /path/to/fmriprep --space MNI152NLin2009cAsym \
  --atlas atlases/public150/public150_MNI152NLin2009cAsym_dseg.nii.gz \
  --roi-map atlases/public150/public150_labels.tsv \
  --dataset dsXXXXXX --task rest --out-dir public_runs/openneuro150
```

These runs train with `--atlas public150`. Orbitofrontal and temporal-pole
parcels often fall partly outside fMRIPrep's BOLD brain mask because of
susceptibility dropout. If extraction stops on their coverage, lower
`--min-coverage` rather than dropping the mask; 0.35 kept all 150 parcels for
the first 20 participants of AOMIC PIOP1 and PIOP2 (ds002785, ds002790), whose
lowest coverage was 39% (left orbitofrontal cortex). Do not pool these runs with
Open-fMIND's. For the same AOMIC participants their parcel series correlated
0.89-0.92 (median over parcels) with Open-fMIND's, which used fMRIPrep 25.2.3,
2 mm output and nilearn's label averaging (the AOMIC derivatives are fMRIPrep
1.4.1 at 3 mm).

**Optional gray-matter weighting.** By default a parcel is the plain mean of
its covered voxels. `--voxel-weights gm` instead weights every voxel of a
cortical parcel by its gray-matter fraction, so a voxel with twice another's
gray matter counts twice as much. The fraction comes from the subject's own
fMRIPrep tissue map (`label-GM_probseg` in `--space`), averaged over each BOLD
voxel's footprint. This down-weights voxels that are mostly CSF or white
matter: at 3 mm the average AOMIC cortical voxel was about 50% gray matter, 25%
CSF and 20% white matter. Subcortical parcels stay plain means, because T1
tissue segmentation calls most of the thalamus (mean gray-matter fraction 0.23)
and nearly all of the pallidum (0.03) white matter, so weighting would reduce
them to a few edge voxels. The flag needs fMRIPrep's anatomical outputs in the
same template and stops if the map is missing, ambiguous or in another space.
Each run's metadata records the map, every parcel's mean weight and its Kish
effective voxel fraction (about 0.86 in cortex). On AOMIC, gray-matter weighted
cortical parcels correlated 0.994 (median) with plain means. A model's MSE on
weighted runs is not comparable with its MSE on plain runs, because the targets
differ. To weight only the model's input and keep plain parcels as targets, use
`--save-voxels` and `train_public --parcel-pooling gm` instead (next paragraph).

**Optional learned voxel weighting.** `--save-voxels` also writes the time
series of every voxel behind a run's parcels to `<out-dir>/run-NNNNN/voxels.npz`
(about 40-75 MB per AOMIC run), with each voxel's gray-matter, white-matter and
CSF fractions when fMRIPrep wrote tissue maps in `--space`. With
`--motion-regress`, the voxels get the same regression as the parcels, so they
still average to the stored parcel series; training checks this. Then:

```bash
python -m neurocircuit.scripts.train_public --runs public_runs/openneuro150 \
  --atlas public150 --parcel-pooling learned --out-dir public_results/learned_pooling
```

This feeds the model a learned weighted average of each parcel's voxels instead
of the stored parcel series. A voxel's weight is a softmax, within its parcel,
of a score computed from its features. The features are the tissue fractions,
temporal SNR, the voxel's SD relative to the parcel's median voxel, its lag-1
autocorrelation, its correlation with the parcel series and its distance from
the parcel centroid, each standardized over the run's voxels. The score comes
from a small network shared by all regions plus a per-region linear term.
`--parcel-pooling learned-dynamic` also lets the weights change every frame:
a voxel's weight then also depends on how far its value in that frame is from
its parcel's consensus, so outlying voxels can be down-weighted (or
up-weighted) frame by frame. The pooling is trained with the model on the same
one-step prediction loss. Two safeguards keep results comparable with the
default:

- All learned terms start at zero, so the initial input is exactly the stored
  parcel series.
- Predictions are still scored against the stored parcel series. If the
  pooling also set its own target, it could make that target easier to predict
  (for instance by smoothing it) without predicting the brain any better.
  Because the target is fixed, MSE and the AR(1) and VAR(1) baselines mean the
  same as with `--parcel-pooling mean`.

`--parcel-pooling gm` instead feeds the model the gray-matter-weighted average
of each cortical parcel's voxels (the weights of `--voxel-weights gm`;
subcortical parcels unchanged), also scored against the stored parcels. Every
mode but `mean` needs BOLD mode and a companion file for every run: `gm` needs
its gray-matter fractions, the learned modes the same features in every run.
The learned modes hold every run's voxels in memory: peak 4.4 GB for the 40
AOMIC runs below, against about 2 GB for `mean` and `gm`. An epoch also takes
7% longer than with `mean`. With `learned-dynamic` the figures are 6.3 GB and
42%. The pooling adds 1,361 parameters to the model's 27,047.

By default the learned modes' signal features summarize the whole retained run,
including the frames being predicted, and that measurably helps them (below).
`--past-voxel-stats SECONDS` computes them from earlier frames only. Frames go
in blocks of SECONDS, and each block gets the statistics of every frame before
it. The first block has no earlier frames, so tissue fractions and position
alone weight it. Every frame is still scored, so results compare directly with
the other modes. With `--past-voxel-stats 30` an epoch takes 25% longer than
with `mean`, and the peak is 5.2 GB. Like every mode, it still z-scores each
run over the whole run, so this is retrospective analysis, not online
forecasting.

**Voxel weighting results.** A 5-fold participant cross-validation on the 40
AOMIC participants above (resting state, TR 0.75 s and 2 s; `fit_public`
defaults with `--drop-initial-frames 3`; one seed) scored every option on the
plain parcels:

| model input | held-out one-step MSE | vs plain parcels (95% CI) | participants improved |
|---|---|---|---|
| plain parcels (`mean`, default) | 0.677 | | |
| `--parcel-pooling gm` | 0.670 | 1.0% (0.8 to 1.3) | 39 of 40 |
| `--parcel-pooling learned` | 0.652 | 3.8% (3.4 to 4.2) | 40 of 40 |
| `--parcel-pooling learned-dynamic` | 0.652 | 3.7% (3.3 to 4.1) | 40 of 40 |
| `--parcel-pooling learned --past-voxel-stats 30` | 0.661 | 2.5% (2.1 to 2.9) | 39 of 40 |

- The learned weights helped at both TRs (3.1% at 0.75 s, 4.4% at 2 s), most
  in cortex (5.7%), by 1.1-1.5% in striatum, thalamus, hippocampus and
  amygdala, and by 0.2% in pallidum.
- About a third of the learned gain relies on features that summarize the
  predicted frames. With `--past-voxel-stats 30`, which never looks ahead, the
  gain was 2.5% instead of 3.8% (1.9% at 0.75 s, 2.9% at 2 s; 3.8% in cortex).
  Its MSE was still 1.4% (1.2 to 1.7) lower than with `gm`, for 38 of 40
  participants.
  The `gm` weights are anatomical, so they cannot look ahead.
- Per-frame weights added nothing: their learned per-frame terms stayed near
  zero.
- In cortex the learned weights put 72% of each parcel's weight on voxels that
  are mostly gray matter. Gray-matter weighting gives the same share; uniform
  weights give 57%. Their strongest correlate was a voxel's lag-1
  autocorrelation (Spearman 0.59 in cortex). Because the loss rewards
  predictable voxels, they may favour slow non-neural signal, such as from
  draining veins, as well as cleaner gray matter.
- The inputs carry the gain, not the model. A ridge VAR(1) fed the same inputs
  improved by as much (1.0% with `gm`, 3.7% learned). With matched inputs the
  NMD stayed 0.3-0.5% behind the per-TR ridge VAR(1) on these data, as it does
  on plain parcels.
- `--voxel-weights gm` runs, whose targets are weighted too, gave the same
  skill over the train-fitted AR(1) as plain runs (7.2% vs 7.1%, p = 0.23).

These options stay off by default because they need voxelwise derivatives,
which Open-fMIND does not share.

The extraction validates template name, ROI coverage, affine/resampling grid,
brain mask when present, and sidecar/header TR. NIfTI extraction currently
holds a run in memory; it is intended for pilots, not a UKB-scale batch job.
Only same-template nearest-neighbor resampling of label maps is permitted.
Optional `--motion-regress` and `--max-fd-fraction` use matching fMRIPrep
confounds if present; without these flags no extra confound regression occurs.
For the voxelwise hemodynamic variant, use the existing
`neurocircuit.scripts.prepare_hemodynamics` command (see
[HCP_HEMODYNAMIC_ADAPTER.md](HCP_HEMODYNAMIC_ADAPTER.md)). The atlas and output
BOLD must be on the same spatial grid; resample the atlas within the template
as needed before that command. Run RAPIDTIDE and prepare its cleaned ROI
matrix, then import the result and fit rsHRF:

```bash
python -m neurocircuit.scripts.import_voxel_hemodynamics \
   --run public_runs/openneuro/run-00000.npz \
   --prepared /path/to/that/runs/prepare_hemodynamics/output \
   --out-dir public_runs/openneuro_hemo
# Repeat for each selected participant with matching output directory.
python -m neurocircuit.scripts.train_public --runs public_runs/openneuro_hemo \
   --out-dir public_results/openneuro_neural --atlas cbgtc_v1 --mode neural
```

The bridge checks the prior prepare_hemodynamics provenance (input path, TR
and ROI schema hash) against the original portable run. It does not double
regress vascular components. Full explicit systemic-waveform inference remains
available in the existing model library and fixed-hemodynamics interface.
Before a large-scale run, compare parcel and voxel correction on the same
subjects, check parcel coverage (particularly VTA and other small nuclei),
and validate known synthetic mechanisms and reliability across repeats.

## Scope of validation

Synthetic tests cover schema matching, lossless portable run storage, BIDS
extraction, timing, subject splits, range handling, HRF interpolation grid,
motion regression, BOLD training and alternating neural training. The actual
RAPIDTIDE 3.2.0 text CLI and rsHRF 1.7.0 were run on synthetic parcel time
series. A live Open-fMIND download could not be completed from the development
environment (network timeout); the downloader follows its published data
card. Real dataset sidecars and empirical model performance remain to be
verified. The Docker/RAP environment and full real-volume preprocessing
were not tested as part of v3.5.

## Atlas and API references

- Schaefer 2018 100-parcel seven-network label names are from the official
  CBIG Schaefer2018 order table (the same source already used by the v3.4
  atlas build): https://github.com/ThomasYeoLab/CBIG/tree/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal .
- Tian 2020 Scale III atlas: https://github.com/yetianmed/subcortex .
- RAPIDTIDE CLI: https://rapidtide.readthedocs.io/en/stable/usage_rapidtide.html .
- rsHRF: https://github.com/BIDS-Apps/rsHRF .
