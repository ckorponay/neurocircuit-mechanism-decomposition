#!/usr/bin/env bash
#SBATCH --job-name=nmd-hcp-solver
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
PROJECT="${1:?project directory}"
CHECKPOINT="${2:?trusted group checkpoint}"
RESULT="${3:?new result directory}"
CODE="$PROJECT/repository/neurocircuit_mechdecomp_codebase_v6"
PYTHON="$PROJECT/.venv/bin/python"
cd "$CODE"
test -x "$PYTHON"
export PATH="$PROJECT/.venv/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -m neurocircuit.scripts.benchmark_hcpya_solver --checkpoint "$CHECKPOINT" \
  --out-dir "$RESULT" --frames "${4:-0}" --precision "${5:-float32}" --threads "${SLURM_CPUS_PER_TASK:-4}"
