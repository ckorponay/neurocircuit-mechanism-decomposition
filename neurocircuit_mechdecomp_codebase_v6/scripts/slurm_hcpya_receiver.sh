#!/usr/bin/env bash
#SBATCH --job-name=nmd-receiver
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
# One arm per task. Use a new output root for each experiment.
set -euo pipefail
umask 077
project="${1:?project}" manifest="${2:?final manifest}" results="${3:?results root}"
case "${SLURM_ARRAY_TASK_ID:?use --array=0-1}" in
  0) arm=anatomical; receiver=(--receiver-penalty 0.15) ;;
  1) arm=independent; receiver=() ;;
  *) exit 2 ;;
esac
cd "$project/repository/neurocircuit_mechdecomp_codebase_v6"
python_bin="$project/.venv/bin/python"
threads="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1
out="$results/$arm"
mkdir -p "$results"
mkdir "$out"
git rev-parse HEAD > "$out/revision.txt"
"$python_bin" -m neurocircuit.scripts.benchmark_hcpya_repeat group \
  --manifest "$manifest" --prepared "$project/prepared_tom" --out-dir "$out/group" \
  --mode neural --steps 108 --map-steps 20 --max-frames 400 --threads "$threads" \
  --preconditioner temporal_block --circuit-mode "$arm"
"$python_bin" -m neurocircuit.scripts.benchmark_hcpya_repeat repeat \
  --checkpoint "$out/group/model.pt" --out-dir "$out/repeat" --steps 4 \
  --map-steps 20 --threads "$threads" "${receiver[@]}"
if [[ "$arm" == anatomical ]]; then
  "$python_bin" -m neurocircuit.scripts.benchmark_hcpya_hrf_control \
    --checkpoint "$out/group/model.pt" --forecast "$out/repeat/forecast.csv" \
    --out-dir "$out/hrf_control" --threads "$threads"
fi
"$python_bin" -m neurocircuit.scripts.benchmark_hcpya_repeat summarize \
  --repeat-dir "$out/repeat" > "$out/summary.json"
echo "Completed $arm"
