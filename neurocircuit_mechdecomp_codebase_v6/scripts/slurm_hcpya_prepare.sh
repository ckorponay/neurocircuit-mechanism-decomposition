#!/usr/bin/env bash
#SBATCH --job-name=nmd-hcp-prep
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
# Usage: sbatch --array=... script PROJECT MANIFEST [PREPARED_DIR]
PROJECT="${1:?project directory}"
MANIFEST="${2:?manifest TSV}"
PREPARED="${3:-$PROJECT/prepared}"
CODE="$PROJECT/repository/neurocircuit_mechdecomp_codebase_v6"
cd "$CODE"
export PATH="$PROJECT/.venv/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1
python -m neurocircuit.scripts.prepare_hcpya --manifest "$MANIFEST" \
  --task-index "${SLURM_ARRAY_TASK_ID:?array task required}" \
  --atlas atlases/cbgtc_v1/cbgtc_v1_MNI152NLin6Asym_dseg.nii.gz \
  --out-dir "$PREPARED" --n-jobs "${SLURM_CPUS_PER_TASK:-1}"
