# Installing NMD v3.5

No RAPIDTIDE or rsHRF installation is assumed. From a clean checkout of the
`optimized-portable-v3` branch, move into `neurocircuit_mechdecomp_codebase_v6`.
Python 3.11 is recommended; the setup accepts Python 3.10–3.12 on macOS and Linux.
The full profile needs internet access for Python packages and (unless skipped)
the three source atlases. It installs into an isolated codebase-local `.venv`
by default, not the system Python or an existing activated environment.

## Full preprocessing + model

```bash
bash scripts/setup_nmd.sh --full
source .venv/bin/activate
```

The script installs the model and test dependencies, RAPIDTIDE 3.2.0,
rsHRF 1.7.0, and nibabel, installs NMD itself as an editable package,
runs `pip check`, checks the actual console executables with `--help`,
validates NumPy/PyTorch conversion, reconstructs the HCP-space 164-region atlas
from checksum-verified source files, checks the reference voxel counts, and
runs the unit tests. No subject data are downloaded or processed in setup.

For an isolated custom environment:

```bash
bash scripts/setup_nmd.sh --full --python python3.11 --venv /path/to/nmd-env
source /path/to/nmd-env/bin/activate
```

The default Linux x86_64 setup preinstalls the CPU PyTorch 2.7.1 wheel
when PyTorch is absent. On macOS it uses compatible wheels from PyPI.
For CUDA training, provision an appropriate compatible PyTorch environment
using the official PyTorch installation instructions for your driver/platform,
then explicitly select it:

```bash
# Activate your intended environment first.
bash scripts/setup_nmd.sh --full --use-current-env
```

An explicit `--use-current-env` installs into that environment; avoid using it
with system Python or an environment shared by other projects. Existing compatible
PyTorch installations are retained. `--torch-backend default` uses the configured
package index rather than preinstalling the Linux CPU wheel. NumPy 1.26 is
retained for compatibility with existing Intel Mac PyTorch wheels.

## Headless preparation from already RAPIDTIDE-cleaned volumes

```bash
bash scripts/setup_nmd.sh --precleaned --venv /path/to/nmd-env
source /path/to/nmd-env/bin/activate
```

Use this profile on an HPC cluster when voxelwise RAPIDTIDE denoising
has already been performed. It installs model/tests, nibabel, rsHRF
1.7.0, and builds and validates the 164-region HCP atlas. It deliberately
does not install RAPIDTIDE (and therefore does not require its Qt GUI
dependencies); it also does not modify a separate existing RAPIDTIDE
environment. It checks rsHRF's CLI and the actual model imports.

This profile can be used with `--skip-atlas` for sites that stage the
verified atlas separately. A standalone installation via
`python -m pip install -r requirements-precleaned.txt` is also supported.
The headless preprocessing profile is not sufficient for workflows that
must execute RAPIDTIDE or retroregress in this environment.

## Public-data student workflow

Add `--public-data` to either profile to install the Hugging Face client,
Parquet reader, requests and nibabel. For Open-fMIND-only work, combine
`--full --public-data --skip-atlas` (or `--model-only --public-data` for
BOLD-only work). See [PUBLIC_DATA_V3_5.md](PUBLIC_DATA_V3_5.md).

## Model only / precomputed hemodynamics

```bash
bash scripts/setup_nmd.sh --model-only
source .venv/bin/activate
```

This omits RAPIDTIDE, rsHRF, nibabel, and atlas downloads in a fresh environment.
It supports model work using existing compatible ROI arrays/hemodynamic NPZ
inputs. It does not remove previously installed preprocessing tools.

To install preprocessing but defer atlas downloads (e.g., a restricted compute
platform where input atlases will be staged separately):

```bash
bash scripts/setup_nmd.sh --full --skip-atlas
```

Later, with the full environment activated and either network access or all eight
source files already present:

```bash
bash scripts/build_cbgtc_v1_hcp.sh
python -m neurocircuit.scripts.check_environment --atlas-only
```

If the source checksum check fails, do not regenerate checksums simply to bypass
the failure: verify that the intended atlas version is being used.

## Manual verification and alternate site installations

```bash
python -m pip check
python -m neurocircuit.scripts.check_environment --profile full
python -m pytest -q tests
```

For a fresh model-only environment, pass `--profile model-only` instead.
The optional direct install `python -m pip install -r requirements-hemodynamics.txt`
remains supported. An editable installation is also possible with
`python -m pip install -e '.[hemodynamics,test]'` (use a suitable PyTorch
environment first on Linux). The checks use executables installed alongside the
selected Python, so they do not silently accept different system versions.

The preprocessing wrapper can use a site-provided RAPIDTIDE executable through
`--rapidtide-executable /path/to/rapidtide`. It never downloads software
silently when processing participants. The currently pinned rsHRF CLI is
installed and checked, but automated conversion of its estimated kernels into
NMD's HRF format remains a separate step; see `HCP_HEMODYNAMIC_ADAPTER.md`.
Tool availability and unit tests are not evidence for mechanistic validity.

## UK Biobank RAP / container

Build from the outer repository root:

```bash
docker build -f neurocircuit_mechdecomp_codebase_v6/RAP_Dockerfile -t nmd:full .
docker run --rm nmd:full
```

For a model-only image, build with `--build-arg NMD_PROFILE=model-only`.
The full image inherits the CUDA-enabled PyTorch runtime, installs the pinned
preprocessing packages, and runs setup checks/tests at build time. Specify
appropriate GPU resources on the execution platform. RAP job orchestration,
permitted image registry, input mounting/staging, and dataset-specific image
space remain site-specific, not accomplished by the Dockerfile itself.

Atlas source images and generated NIfTI atlases are **not** baked into the image
or redistributed in the repository. Build from the checksummed sources in a
network-enabled environment, validate, and stage the resulting atlas and label
schema in your project's approved storage before running RAP jobs. The HCP atlas
is in MNI152NLin6Asym. Verify the actual source image grid/template for every new
cohort (particularly native-space or differently registered UKB/CAN-BIND scans);
do not substitute an atlas from another template merely because dimensions match.

## Reproducibility

RAPIDTIDE and rsHRF releases are pinned; the atlas input hashes are pinned.
Not all transitive Python packages are locked across operating systems. Record
the final environment used with `python -m pip freeze > nmd-environment.txt`
and retain its provenance with analysis outputs. A successful local or container
setup is not a replacement for the empirical HCP pilot and synthetic validation.
