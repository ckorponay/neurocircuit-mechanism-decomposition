#!/usr/bin/env bash
#SBATCH --job-name=nmd-hcp-fit
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
set -euo pipefail
# Usage: sbatch script PROJECT MANIFEST RESULT_ROOT MODE [group_steps] [repeat_steps] [map_steps] [max_frames] [PREPARED_DIR] [preconditioner] [circuit_mode]
PROJECT="${1:?project directory}"
MANIFEST="${2:?manifest TSV}"
RESULT="${3:?new result directory}"
MODE="${4:?bold or neural}"
PREPARED="${9:-$PROJECT/prepared}"
PRECONDITIONER="${10:-diagonal}"
CIRCUIT_MODE="${11:-anatomical}"
CODE="$PROJECT/repository/neurocircuit_mechdecomp_codebase_v6"
cd "$CODE"
PYTHON="$PROJECT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "NMD project environment missing. Run scripts/setup_nmd.sh --precleaned --venv $PROJECT/.venv first." >&2
  exit 2
fi
export PATH="$PROJECT/.venv/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$RESULT"
"$PYTHON" -m neurocircuit.scripts.benchmark_hcpya_repeat group --manifest "$MANIFEST" \
  --prepared "$PREPARED" --out-dir "$RESULT/group" --mode "$MODE" \
  --steps "${5:-180}" --map-steps "${7:-100}" --max-frames "${8:-400}" --threads "${SLURM_CPUS_PER_TASK:-4}" \
  --preconditioner "$PRECONDITIONER" --circuit-mode "$CIRCUIT_MODE"
"$PYTHON" -m neurocircuit.scripts.benchmark_hcpya_repeat repeat --checkpoint "$RESULT/group/model.pt" \
  --out-dir "$RESULT/repeat" --steps "${6:-80}" --map-steps "${7:-100}" --threads "${SLURM_CPUS_PER_TASK:-4}"
