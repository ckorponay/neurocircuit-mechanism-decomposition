# Neurocircuit Mechanism Decomposition (Transformer–SSM)

## Quick start

For the latest portable branch, move into the codebase first:
```bash
cd neurocircuit_mechdecomp_codebase_v6
bash scripts/setup_nmd.sh --full
source .venv/bin/activate
```

The full setup includes the pinned RAPIDTIDE and rsHRF tools, verified HCP-space
164-region atlas construction, and unit tests. Use `--model-only` for precomputed
inputs, or `--full --skip-atlas` to defer atlas download. See
[installation and RAP deployment](neurocircuit_mechdecomp_codebase_v6/docs/INSTALLATION.md).
The original conda instructions below refer to the legacy reference workflow.

## Documentation

- **Protocol:** `docs/PROTOCOL.md` (step-by-step runbook)
- **Workflow overview:** `docs/WORKFLOW.md` (formal end-to-end description)

### 1) Create an environment
```bash
conda env create -f environment.yml
conda activate neurocircuit-mechdecomp
```

### 2) Run a smoke test
```bash
python -m neurocircuit.scripts.smoke_test
```

### 3) Train (skeleton)
```bash
python -m neurocircuit.scripts.train --config configs/hcpya_example.yaml
```

> **Note:** This is a clean, reproducible scaffold. Replace placeholders (data loading, evaluation, logging) with your project specifics.

## Repo structure

```
neurocircuit-mechdecomp/
  neurocircuit/                # library code (installable package)
    data/                      # dataset abstractions + loaders
    models/                    # Transformer head, SSM head, coupling
    ops/                       # masking, lag embeddings, Kalman ops
    scripts/                   # entrypoints (train/eval/smoke_test)
    utils/                     # config, seeding, metrics
  configs/                     # YAML configs
  tests/                       # minimal shape/sanity tests
  paper/                       # paper build assets (optional)
```

## Citation

- Code: https://github.com/<your-username>/neurocircuit-mechanism-decomposition
- Preprint: *(bioRxiv link once posted)*

A `CITATION.cff` is included for GitHub citation export.


## Pilot50 volumetric rest demo (optional)

This repo includes a minimal, runnable **~50-subject volumetric resting-state pilot** that mirrors the `Pilot50` bundle:

- Make a fixed **striatal K-parcellation** in MNI space
- Convert 4D volumetric rest NIfTIs -> compressed NPZ token files (C, S, optional Th/A/H/MB)
- Run a tiny loop-aware training stub for quick feasibility outputs

### Inputs
Create `lists/subjects_volrest.tsv` with 2 columns (no header):

```
sub-100307	/path/to/sub-100307_rest_bold.nii.gz
sub-100408	/path/to/sub-100408_rest_bold.nii.gz
...
```

### Run
Edit atlas/mask paths in `pilot50/pilot50_run.sh`, then:

```bash
bash pilot50/pilot50_run.sh
```

Outputs will land in `outputs/pilot50/`.

> The full mechanistic Transformer–SSM architecture described in the paper lives in `neurocircuit/models/`.
> The Pilot50 scripts are a lightweight scaffold for producing quick, feasibility artifacts.

## Protocol (how scripts fit together)

For an end-to-end overview (preprocessing → training → extracting routing/lag metrics), see:

- `docs/PROTOCOL.md`

## Public-data experiments (v3.5)

See the [student Open-fMIND / OpenNeuro walkthrough](neurocircuit_mechdecomp_codebase_v6/docs/PUBLIC_DATA_V3_5.md) and [starter notebook](neurocircuit_mechdecomp_codebase_v6/examples/public_data_student.ipynb). The public 150-region atlas is intentionally separate from the 164-region mechanistic atlas.
