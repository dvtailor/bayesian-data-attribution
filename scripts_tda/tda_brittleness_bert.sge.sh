#!/bin/bash
# SGE launcher template for tda_brittleness_bert.sh.
#
# This file is a starting point for running the experiment as an SGE job array.
# Adapt the directives and environment setup below to match your cluster before
# submitting.
#
# Submit with:
#   qsub tda_brittleness_bert.sge.sh <tda_method>
#
# The job array size (#$ -t) must equal N_SEEDS * N_QUERY (5 * 50 = 250).

# TODO: Set the job class / queue appropriate for your cluster
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -jc YOUR_GPU_JOB_CLASS   # TODO: replace with your cluster's GPU job class
#$ -t 1-250

# --- Cluster environment setup -----------------------------------------------
# TODO: Source your cluster's environment init script if required, e.g.:
# . /path/to/your/cluster/env_setup.sh

# TODO: Set proxy variables if your cluster requires them, e.g.:
# export HTTP_PROXY=http://your-proxy:port/
# export HTTPS_PROXY=$HTTP_PROXY
# export http_proxy=$HTTP_PROXY
# export https_proxy=$HTTP_PROXY

# TODO: Set HuggingFace cache paths if needed, e.g.:
# export HF_HOME=/path/to/your/huggingface/cache
# export HF_HUB_CACHE="$HF_HOME/hub"
# export HF_DATASETS_CACHE="$HF_HOME/datasets"

# TODO: Activate your Python environment, e.g.:
# source "$HOME/miniconda3/bin/activate" tda
# or: conda activate tda
# or: source /path/to/venv/bin/activate
# -----------------------------------------------------------------------------

if [ $# -eq 0 ]; then
    echo "Usage: qsub $0 <tda_method>"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# TODO: Set a scratch/temp directory available on your cluster nodes
TEMP_SAVE_DIR="${TEMP_SAVE_DIR:-$HOME/scratch}"

export TEMP_SAVE_DIR
export SCRIPT_DIR

bash "$SCRIPT_DIR/tda_brittleness_bert.sh" "$1" "$SGE_TASK_ID"
