# Neurocircuit Mechanism Decomposition (NMD)

**An anatomy-informed Transformer–state-space framework for modeling human brain circuit dynamics from fMRI.**

> **New to the experimental V4 development branch?** Start with the [V4 student guide](neurocircuit_mechdecomp_codebase_v6/docs/STUDENT_GUIDE_V4.md) for the latest implementation, development history, and hands-on experiments. The portable quick start below describes the existing public-data workflow; the guide also identifies the newer experimental estimators.

For the exploratory four-run HCP-YA validation on an institutional Slurm cluster, see the [HCP-YA repeat-acquisition pilot guide](neurocircuit_mechdecomp_codebase_v6/docs/HCPYA_REPEAT_VALIDATION.md).

## Overview

Neurocircuit Mechanism Decomposition (NMD) is a research framework for investigating the latent neural and physiological processes underlying functional MRI (fMRI) signals. Its central objective is to move beyond descriptive functional connectivity toward temporally resolved, anatomically informed models of circuit interactions.

NMD combines context-dependent interregional routing, state-space dynamics, anatomical connectivity constraints and hemodynamic observation modeling. Its initial scientific focus is corticostriatal and cortico-basal ganglia-thalamo-cortical circuitry, with a modular design intended to support broader circuit investigations.

The framework is under active development. Predictive accuracy, latent-state reconstruction and mechanistic validity are distinct objectives; inferred neural states and routing parameters should not be treated as validated biological measurements.

## Modeling framework

- **Transformer:** models context-dependent regional interactions and temporal routing within anatomically specified pathways.
- **State-space model (SSM):** represents latent temporal dynamics and their evolution.
- **Anatomical constraints:** restrict candidate interactions according to the selected circuit graph, with separate components for cortical dynamics and propagation.
- **Hemodynamic modeling:** supports local hemodynamic response functions (HRFs) and fixed systemic physiological inputs in the explicit observation-model interface.
- **Alternating inference and learning:** estimates latent states conditional on observations and updates model parameters conditional on inferred states.

The public-data training workflow currently supports two modes:

| Mode | Objective | Interpretation |
| --- | --- | --- |
| `bold` | Retrospective one-step BOLD prediction | Observed signal dynamics, not direct neural activity |
| `neural` | Alternating latent-state inference and dynamics learning using vascular-cleaned BOLD and fixed HRFs | Model-dependent latent estimates requiring independent validation |

The public neural workflow is distinct from the full explicit systemic-physiology observation model. Anatomical constraints are modeling priors, not proof of causal interactions.

## Quick start

Python 3.11 is recommended (3.10–3.12 supported by the setup script on macOS and Linux).

```bash
git clone --branch optimized-portable-v3 https://github.com/ckorponay/neurocircuit-mechanism-decomposition.git
cd neurocircuit-mechanism-decomposition/neurocircuit_mechdecomp_codebase_v6
bash scripts/setup_nmd.sh --model-only --public-data
source .venv/bin/activate
```

Run a small synthetic training and evaluation example:

```bash
python -m neurocircuit.scripts.public_demo --out-dir public_runs/synthetic
python -m neurocircuit.scripts.train_public \
  --runs public_runs/synthetic --out-dir public_results/synthetic \
  --mode bold --epochs 1 --max-frames 40
```

Inspect `public_results/synthetic/metrics.json` for held-out BOLD prediction error and baseline comparisons. This example checks the training workflow; it is not a mechanistic recovery benchmark.

### Installation profiles

Run the following commands from `neurocircuit_mechdecomp_codebase_v6`.

| Use case | Setup command |
| --- | --- |
| Model development with existing inputs | `bash scripts/setup_nmd.sh --model-only` |
| Public BOLD data experiments | `bash scripts/setup_nmd.sh --model-only --public-data` |
| Full volumetric preprocessing and modeling | `bash scripts/setup_nmd.sh --full` |
| Public parcel-level hemodynamic experiments | `bash scripts/setup_nmd.sh --full --public-data --skip-atlas` |
| Full preprocessing plus public-data tools | `bash scripts/setup_nmd.sh --full --public-data` |

Activate `.venv` after setup. The full profile installs RAPIDTIDE 3.2.0, rsHRF 1.7.0 and atlas-building dependencies, and performs environment and test checks. Atlas construction uses checksum-verified source files. Setup does not download participant data.

For GPU environments, custom installations and UK Biobank Research Analysis Platform (RAP) container deployment, see the [installation guide](neurocircuit_mechdecomp_codebase_v6/docs/INSTALLATION.md).

## Data and anatomical representations

| Atlas | Regions | Intended use |
| --- | ---: | --- |
| Canonical mechanistic atlas (`cbgtc_v1`) | 164 | Primary volumetric circuit-modeling workflow in MNI152NLin6Asym space |
| Public-data atlas (`public150`) | 150 | Exploratory experiments using compatible pre-parcellated public data |

The public atlas combines 100 Schaefer cortical parcels with Tian Scale III subcortical parcels (20 striatal, 14 thalamic, 8 hippocampal, 4 amygdala and 4 pallidal). Its pallidal subdivisions are not equivalent to GPe/GPi, and several smaller nuclei and pathways cannot be resolved with this representation. The two atlas schemas are not interchangeable.

Supported research workflows include HCP-oriented volumetric inputs, compatible precomputed regional arrays and hemodynamic inputs, Open-fMIND regional time series, and appropriately preprocessed OpenNeuro BIDS derivatives. Cohort-specific image space, temporal sampling, ROI coverage and preprocessing must be verified before analysis.

## Public-data experiments

### Open-fMIND

Start with a small number of resting-state runs from the [Open-fMIND dataset](https://huggingface.co/datasets/cbarbano/open-fmind). Review the dataset access and licensing requirements before downloading.

```bash
python -m neurocircuit.scripts.prepare_public openfmind \
  --out-dir public_runs/openfmind --max-runs 10 \
  --confounds --motion-regress --max-fd-fraction 0.2

python -m neurocircuit.scripts.train_public \
  --runs public_runs/openfmind --out-dir public_results/openfmind_bold \
  --atlas public150 --mode bold --epochs 2
```

The workflow uses quasiraw regional data, retains regular temporal sampling, and keeps runs from each dataset/participant together during splitting. Optional motion regression and run-level motion exclusion are explicit. Whole-segment preprocessing makes this a retrospective evaluation rather than prospective real-time forecasting.

### OpenNeuro

The volumetric workflow accepts compatible preprocessed BIDS derivatives. For the canonical atlas, use images registered to MNI152NLin6Asym and verify spatial alignment and coverage. Raw BOLD data require preprocessing first.

See the [public-data walkthrough](neurocircuit_mechdecomp_codebase_v6/docs/PUBLIC_DATA_V3_5.md) and [starter notebook](neurocircuit_mechdecomp_codebase_v6/examples/public_data_student.ipynb) for commands, data preparation, quality control and limitations.

## Hemodynamic modeling

NMD incorporates tools for separating candidate systemic vascular contributions from BOLD dynamics and accounting for regional variation in the HRF.

- **RAPIDTIDE:** estimates lagged systemic low-frequency signal contributions and associated fit parameters.
- **rsHRF:** estimates local HRF shapes from resting-state BOLD observations.
- **Explicit observation modeling:** supports fixed hemodynamic inputs in the model library.

Voxelwise RAPIDTIDE is the preferred route for primary volumetric analyses. Parcel-level processing is available as an exploratory sensitivity analysis; it cannot capture within-parcel vascular heterogeneity and uses a different systemic probe.

With the full public-data environment installed, a parcel-level pilot can be run using:

```bash
python -m neurocircuit.scripts.prepare_parcel_hemodynamics \
  --runs public_runs/openfmind --out-dir public_runs/openfmind_hemo \
  --rshrf --nprocs 1

python -m neurocircuit.scripts.train_public \
  --runs public_runs/openfmind_hemo --out-dir public_results/openfmind_neural \
  --atlas public150 --mode neural --epochs 2 --map-steps 50 --outer-steps 2
```

Review fit masks, delay distributions, residual variance and HRF quality before training. The public neural workflow uses vascular-cleaned observations and does not subtract the systemic component again. HRF estimates and vascular regressors are model-dependent and do not establish a uniquely identifiable neural/vascular decomposition.

See the [hemodynamic adapter guide](neurocircuit_mechdecomp_codebase_v6/docs/HCP_HEMODYNAMIC_ADAPTER.md) for the volumetric interface and the public-data walkthrough for the parcel-level workflow.

## Training, evaluation and outputs

Public-data training separates participants into training, validation and test sets. Model parameters are learned from training participants; validation should guide model selection and test data should remain reserved for final evaluation.

In BOLD mode, evaluation includes one-step prediction error and comparisons with persistence and training-fitted diagonal AR(1) baselines where applicable. In neural mode, held-out latent states are inferred with frozen model weights; outputs include reconstruction errors, dynamics residuals, inferred states (`x_hat`), state-space parameters (`A_d`, `B_d`) and routing/lag summaries.

Use separate output directories for each experiment. Retain the configuration, dataset provenance, participant split, atlas schema, software environment and random seeds. Do not commit participant data, credentials or generated analysis outputs to Git.

## Validation and research roadmap

| Validation level | Question | Status / next step |
| --- | --- | --- |
| Computational | Does the implementation execute correctly? | Unit tests and synthetic workflow checks are available |
| Predictive | Does it outperform simple baselines on held-out participants? | Evaluation driver available; empirical benchmarking required |
| Mechanistic | Does it recover known latent dynamics, routing and delays? | Controlled synthetic ground-truth experiments required |
| Physiological | Can neural and vascular contributions be distinguished? | Compare correction strategies and test recovery under known hemodynamic variation |
| Reliability | Are inferred quantities reproducible across repeated scans? | Empirical test–retest evaluation required |
| Biological validity | Do inferred mechanisms respond appropriately to tasks and perturbations? | Independent empirical validation required |

Priority research directions include synthetic recovery experiments, architecture and hemodynamic ablations, comparison with conventional time-series and learned-model baselines, test–retest reliability, task/perturbation validation and cross-cohort generalization.

The v3.5 documentation reports synthetic training and preprocessing tests, including execution of the pinned hemodynamic tools on synthetic parcel data. It also reports that live Open-fMIND retrieval was not completed in the development environment and that full real-volume and Docker/RAP testing was outside that release's validation scope. Consult the linked guides and subsequent experiment records for evidence of further validation.

## Development and reproducibility

From the active codebase directory:

```bash
python -m pip check
python -m pytest -q tests
python -m pip freeze > nmd-environment.txt
```

For full-profile environment verification:

```bash
python -m neurocircuit.scripts.check_environment --profile full
```

Use `--profile model-only` for a model-only installation. When contributing, add tests for changed behavior and document scientific assumptions separately from implementation checks.

## Documentation

| Resource | Purpose |
| --- | --- |
| [Installation and deployment](neurocircuit_mechdecomp_codebase_v6/docs/INSTALLATION.md) | Setup profiles, atlas construction, GPU and RAP deployment |
| [Public-data workflow](neurocircuit_mechdecomp_codebase_v6/docs/PUBLIC_DATA_V3_5.md) | Synthetic examples, Open-fMIND, OpenNeuro, training and evaluation |
| [Student starter notebook](neurocircuit_mechdecomp_codebase_v6/examples/public_data_student.ipynb) | Guided entry point for new contributors |
| [Hemodynamic adapter](neurocircuit_mechdecomp_codebase_v6/docs/HCP_HEMODYNAMIC_ADAPTER.md) | Volumetric hemodynamic preparation and model inputs |

The active portable implementation resides in `neurocircuit_mechdecomp_codebase_v6/`. Earlier scaffold and Pilot50 material should be treated as legacy examples rather than the primary installation or training workflow.

## Citation

Repository: https://github.com/ckorponay/neurocircuit-mechanism-decomposition

For reproducible attribution, cite the specific branch and commit used in an analysis. See `CITATION.cff` for repository citation metadata where available.

---

**Research software:** NMD is an evolving research framework, not a clinically validated tool for measuring neural activity or diagnosing disease.
