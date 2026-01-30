#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -jc gpub-container_g1.24h
#$ -ac d=nvcr-cuda-11.8.0-ubuntu20.04
#$ -t 1-975
# NOTE: Update -t based on tuning mode:
#       MODE 1 (tune proj_dim): 1-375 (3 seeds × 5 proj_dim × 25 queries)
#       MODE 2 (tune obs_noise): 1-975 (3 seeds × 13 obs_noise × 25 queries)

# raiden initializations
. /fefs/opt/dgx/env_set/nvcr-cuda11.8.0-cudnn8-ubuntu20.04.sh
export MY_PROXY_URL="http://10.1.10.1:8080/"
export HTTP_PROXY=$MY_PROXY_URL
export HTTPS_PROXY=$MY_PROXY_URL
export FTP_PROXY=$MY_PROXY_URL
export http_proxy=$MY_PROXY_URL
export https_proxy=$MY_PROXY_URL
export ftp_proxy=$MY_PROXY_URL

export HF_HOME=/data/gabi/$USER/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

# Check if tda_method argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <tda_method>"
    echo "Example: $0 infogain"
    exit 1
fi

# Get tda_method from command line argument
tda_method="$1"

SEEDS=(1071 6637 3918)  # First 3 seeds from tda_brittleness_tune.sh
SUBSET_SIZE=50
PROJ_MAX_BATCH_SIZE=16 # on DGX nodes
TEMP_SAVE_DIR="/home/dharmesh/scratch/"
SAME_CLASS_SELECTION=true

# Configuration for job array
N_QUERY=25

# ============================================================================
# TUNING MODE: Choose which hyperparameter to tune
# Comment out one section and uncomment the other to switch modes
# ============================================================================

# --- MODE 1: Tune projection dimensionality (proj_dim) ---
# Fixed: obs_noise = 1e2
# Tuning: proj_dim in [1024, 2048, 4096, 8192, 20480]
# Total jobs = 3 seeds × 5 proj_dim × 25 queries = 375

# OBS_NOISE=1e2  # Fixed
# PROJ_DIM_ARRAY=(1024 2048 4096 8192 20480)
# N_PROJ_DIM=${#PROJ_DIM_ARRAY[@]}
# 
# task_index=$((SGE_TASK_ID - 1))
# seed_index=$((task_index / (N_PROJ_DIM * N_QUERY)))
# remaining=$((task_index % (N_PROJ_DIM * N_QUERY)))
# proj_dim_index=$((remaining / N_QUERY))
# idx_query=$((remaining % N_QUERY))
# 
# seed=${SEEDS[$seed_index]}
# proj_dim=${PROJ_DIM_ARRAY[$proj_dim_index]}

# --- MODE 2: Tune observation noise (obs_noise) ---
# Fixed: proj_dim = 20480
# Tuning: obs_noise in [1e-6, 1e-5, ..., 1e6]
# Total jobs = 3 seeds × 13 obs_noise × 25 queries = 975

PROJ_DIM=20480  # Fixed
OBS_NOISE_ARRAY=(1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1e0 1e1 1e2 1e3 1e4 1e5 1e6)
N_OBS_NOISE=${#OBS_NOISE_ARRAY[@]}

task_index=$((SGE_TASK_ID - 1))
seed_index=$((task_index / (N_OBS_NOISE * N_QUERY)))
remaining=$((task_index % (N_OBS_NOISE * N_QUERY)))
obs_noise_index=$((remaining / N_QUERY))
idx_query=$((remaining % N_QUERY))

seed=${SEEDS[$seed_index]}
obs_noise=${OBS_NOISE_ARRAY[$obs_noise_index]}

# ============================================================================

echo "SGE_TASK_ID: ${SGE_TASK_ID}"
echo "tda_method: ${tda_method}"
echo "seed: ${seed}"
echo "seed_index: ${seed_index}"
echo "idx_query: ${idx_query}"

# Print tuning parameters based on mode
if [ -n "${proj_dim_index+x}" ]; then
    echo "proj_dim: ${proj_dim} (tuning)"
    echo "proj_dim_index: ${proj_dim_index}"
    echo "obs_noise: ${OBS_NOISE} (fixed)"
else
    echo "proj_dim: ${PROJ_DIM} (fixed)"
    echo "obs_noise: ${obs_noise} (tuning)"
    echo "obs_noise_index: ${obs_noise_index}"
fi

echo "subset_size: ${SUBSET_SIZE}"
echo "same_class_selection: ${SAME_CLASS_SELECTION}"

source $HOME/miniconda3/bin/activate tda
cd $HOME/workspace_new/bayesian-data-attribution/scripts_tda/

# Set appropriate values based on tuning mode
if [ -n "${proj_dim_index+x}" ]; then
    # MODE 1: Tuning proj_dim
    PROJ_DIM_VAL="${proj_dim}"
    OBS_NOISE_VAL="${OBS_NOISE}"
else
    # MODE 2: Tuning obs_noise
    PROJ_DIM_VAL="${PROJ_DIM}"
    OBS_NOISE_VAL="${obs_noise}"
fi

command="python tda_brittleness_bert_tune.py \
            --tda_method=\"${tda_method}\" \
            --temp_save_dir=\"${TEMP_SAVE_DIR}\" \
            --idx_query=\"${idx_query}\" \
            --proj_max_batch_size=\"${PROJ_MAX_BATCH_SIZE}\" \
            --proj_dim=\"${PROJ_DIM_VAL}\" \
            --obs_noise=\"${OBS_NOISE_VAL}\" \
            --seed=\"${seed}\" \
            --subset_size=\"${SUBSET_SIZE}\""

# Add same_class_selection flag if it's set to true
if [ "$SAME_CLASS_SELECTION" = "true" ]; then
    command="$command --same_class_selection"
fi
echo ${command}

eval $command
