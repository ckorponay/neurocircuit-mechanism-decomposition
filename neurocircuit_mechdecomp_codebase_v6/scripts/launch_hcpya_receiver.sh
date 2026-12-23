#!/usr/bin/env bash
# Specific 24-subject TomMethod pilot after reviewing both preparation arrays.
set -euo pipefail
umask 077
project="${1:?absolute path to NMD_HCPYA}"
cd "$project/repository/neurocircuit_mechdecomp_codebase_v6"
python_bin="$project/.venv/bin/python"
pilot="$project/tom_pilot24"
mkdir -p "$project/logs" "$project/results"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
"$python_bin" -c 'import torch'
"$python_bin" -m unittest discover -s tests -p test_receiver.py -v
work=$(mktemp -d "$project/results/tom24_receiver_XXXXXXXX")
echo "Experiment: $work"
"$python_bin" -m neurocircuit.scripts.assemble_hcpya_pilot \
    --primary "$pilot/manifest.tsv" --reserve "$pilot/reserve.tsv" \
    --prepared "$project/prepared_tom" --output "$work/manifest.tsv" \
    --expected-primary 0 1 2 3 64 65 66 67 72 73 74 75 80 81 82 83 \
    --expected-reserve 12 13 14 15
"$python_bin" -c '
import sys
from collections import Counter
from neurocircuit.data.public import subject_split
from neurocircuit.scripts.benchmark_hcpya_repeat import manifest_paths
from neurocircuit.scripts.benchmark_empirical import load_records
from neurocircuit.atlas.cbgtc_v1 import canonical_roi_ids
paths = manifest_paths(sys.argv[1], sys.argv[2])
records, _ = load_records(paths, "neural", canonical_roi_ids())
if len(records) != 96:
    raise ValueError("Expected 96 validated runs")
print("Runs per split:", dict(Counter(subject_split(records, seed=0))))
' "$work/manifest.tsv" "$project/prepared_tom"
sbatch --array=0-1 --output="$project/logs/tom24_receiver_%A_%a.log" \
    scripts/slurm_hcpya_receiver.sh "$project" "$work/manifest.tsv" "$work"
