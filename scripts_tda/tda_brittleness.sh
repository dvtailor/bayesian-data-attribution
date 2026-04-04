#!/bin/bash
# Run the TDA brittleness experiment (image classification) across seeds and query indices.
#
# Usage:
#   bash tda_brittleness.sh <tda_method> <task_id>
#
# Arguments:
#   tda_method  TDA method to use (e.g. random, trak, infogain, infogain_approx, infoloss)
#   task_id     1-based task index in [1, N_SEEDS * N_QUERY] used to determine
#               which (seed, idx_query) pair to run. When submitting a job array
#               on a cluster, pass the scheduler's task ID here (e.g. $SGE_TASK_ID).
#
# Configuration:
#   DATASET       Dataset to use                   (default: fmnist)
#   TEMP_SAVE_DIR Directory for temporary files    (default: /tmp/tda_scratch)
#   SCRIPT_DIR    Directory containing tda_brittleness.py
#                 (default: directory of this script)

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable defaults (override via environment variables)
# ---------------------------------------------------------------------------
DATASET="${DATASET:-fmnist}"
TEMP_SAVE_DIR="${TEMP_SAVE_DIR:-/tmp/tda_scratch}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
if [ $# -lt 2 ]; then
    echo "Usage: $0 <tda_method> <task_id>"
    echo "Example: $0 random 1"
    exit 1
fi

tda_method="$1"
task_id="$2"

# ---------------------------------------------------------------------------
# Method-specific hyperparameters
# ---------------------------------------------------------------------------
if [[ "$tda_method" == "infogain" || "$tda_method" == "infogain_approx" || "$tda_method" == "infoloss" ]]; then
    if [[ "$DATASET" == "cifar10" ]]; then
        obs_noise=1e5
    elif [[ "$DATASET" == "fmnist" ]]; then
        obs_noise=1e2
    else
        obs_noise=1e-6
    fi
else
    obs_noise=1e-6
fi

# ---------------------------------------------------------------------------
# Job array decomposition
# ---------------------------------------------------------------------------
SEEDS=(1071 6637 3918 4420 5251)
PROJ_MAX_BATCH_SIZE=16
SAME_CLASS_SELECTION=true
N_QUERY=100

task_index=$((task_id - 1))
seed_index=$((task_index / N_QUERY))
idx_query=$((task_index % N_QUERY))
seed=${SEEDS[$seed_index]}

echo "task_id:              ${task_id}"
echo "tda_method:           ${tda_method}"
echo "dataset:              ${DATASET}"
echo "seed:                 ${seed}"
echo "idx_query:            ${idx_query}"
echo "same_class_selection: ${SAME_CLASS_SELECTION}"
echo "temp_save_dir:        ${TEMP_SAVE_DIR}"

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
cd "$SCRIPT_DIR"

command="python tda_brittleness.py \
            --tda_method=\"${tda_method}\" \
            --dataset=\"${DATASET}\" \
            --temp_save_dir=\"${TEMP_SAVE_DIR}\" \
            --idx_query=\"${idx_query}\" \
            --proj_max_batch_size=\"${PROJ_MAX_BATCH_SIZE}\" \
            --obs_noise=\"${obs_noise}\" \
            --seed=\"${seed}\""

if [ "$SAME_CLASS_SELECTION" = "true" ]; then
    command="$command --same_class_selection"
fi

echo "${command}"
eval $command
