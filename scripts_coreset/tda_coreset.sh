#!/bin/bash
# Run the TDA coreset experiment across seeds.
#
# Usage:
#   bash tda_coreset.sh <tda_method> <task_id> [class_balanced]
#
# Arguments:
#   tda_method      TDA method to use (random, trak, kroninfluence, infogain,
#                   infogain_approx, infoloss, repsim, tracin)
#   task_id         1-based task index in [1, N_SEEDS] mapping to a seed.
#                   When submitting a job array on a cluster, pass the
#                   scheduler's task ID here (e.g. $SGE_TASK_ID).
#   class_balanced  true/false — only for trak, kroninfluence, repsim, tracin
#                   (default: false)
#
# Configuration:
#   DATASET       Dataset to use                   (default: cifar10)
#   TEMP_SAVE_DIR Directory for temporary files    (default: /tmp/tda_scratch)
#   SCRIPT_DIR    Directory containing tda_coreset.py
#                 (default: directory of this script)

set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable defaults (override via environment variables)
# ---------------------------------------------------------------------------
DATASET="${DATASET:-cifar10}"
TEMP_SAVE_DIR="${TEMP_SAVE_DIR:-/tmp/tda_scratch}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
if [ $# -lt 2 ]; then
    echo "Usage: $0 <tda_method> <task_id> [class_balanced]"
    echo "Example: $0 trak 1 true"
    echo "Available methods: random, trak, kroninfluence, infogain, infogain_approx, infoloss, repsim, tracin"
    echo "class_balanced: true/false (only for trak, kroninfluence, repsim, and tracin; default: false)"
    exit 1
fi

tda_method="$1"
task_id="$2"
CLASS_BALANCED="${3:-false}"

# ---------------------------------------------------------------------------
# Method-specific hyperparameters
# ---------------------------------------------------------------------------
if [ "${tda_method}" == "infoloss" ]; then
    obs_noise=1e4
elif [ "${tda_method}" == "infogain" ]; then
    obs_noise=1e3
elif [ "${tda_method}" == "infogain_approx" ]; then
    obs_noise=1e5
else
    obs_noise=1e5
fi

# ---------------------------------------------------------------------------
# Job array decomposition (one task per seed)
# ---------------------------------------------------------------------------
SEEDS=(1071 6637 3918 4420 5251)
PROJ_MAX_BATCH_SIZE=16
KRONINFLUENCE_TRAIN_BATCH_SIZE=512

seed_index=$((task_id - 1))
seed=${SEEDS[$seed_index]}

echo "task_id:       ${task_id}"
echo "tda_method:    ${tda_method}"
echo "dataset:       ${DATASET}"
echo "seed:          ${seed}"
echo "obs_noise:     ${obs_noise}"
echo "class_balanced: ${CLASS_BALANCED}"
echo "temp_save_dir: ${TEMP_SAVE_DIR}"

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
cd "$SCRIPT_DIR"

CLASS_BALANCED_FLAG=""
if [ "${CLASS_BALANCED}" == "true" ]; then
    CLASS_BALANCED_FLAG="--class_balanced"
fi

command="python tda_coreset.py \
            --tda_method=\"${tda_method}\" \
            --dataset=\"${DATASET}\" \
            --seed=\"${seed}\" \
            --temp_save_dir=\"${TEMP_SAVE_DIR}\" \
            --proj_max_batch_size=\"${PROJ_MAX_BATCH_SIZE}\" \
            --obs_noise=\"${obs_noise}\" \
            --kroninfluence_train_batch_size=\"${KRONINFLUENCE_TRAIN_BATCH_SIZE}\" \
            ${CLASS_BALANCED_FLAG}"

echo "${command}"
eval $command
