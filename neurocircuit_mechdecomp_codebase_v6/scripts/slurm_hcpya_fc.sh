#!/bin/bash
#SBATCH --job-name=nmd_fc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
# Submit from the codebase directory using sbatch --output=... this_script PROJECT CHECKPOINT.
set -euo pipefail
umask 077
project=${1:?Project root required}
checkpoint=${2:?Group checkpoint required}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
python="$project/.venv/bin/python"
test -x "$python" || { echo "Missing environment at $python"; exit 1; }
test -r "$checkpoint" || { echo "Cannot read $checkpoint"; exit 1; }
test -f neurocircuit/scripts/benchmark_hcpya_fc.py || { echo "Submit from the codebase directory"; exit 1; }
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
out="$project/results/tom_fc_${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
echo "Results directory $out"
git rev-parse HEAD
"$python" -m neurocircuit.scripts.benchmark_hcpya_fc --self-test
"$python" -m neurocircuit.scripts.benchmark_hcpya_fc \
    --checkpoint "$checkpoint" --out-dir "$out" \
    --threads "${SLURM_CPUS_PER_TASK:-4}" --sd 0.10
