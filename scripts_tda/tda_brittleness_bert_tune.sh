#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -jc gpu-container_g1.24h
#$ -ac d=nvcr-cuda-11.8.0-ubuntu20.04
#$ -t 1-975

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
OBS_NOISE=(1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1e0 1e1 1e2 1e3 1e4 1e5 1e6)
SUBSET_SIZE=50

PROJ_MAX_BATCH_SIZE=16 # on DGX nodes
TEMP_SAVE_DIR="/home/dharmesh/scratch/"
SAME_CLASS_SELECTION=true

# Configuration for job array
N_QUERY=25
N_OBS_NOISE=${#OBS_NOISE[@]}  # Automatically infer from array length (13)

# Calculate seed_index, obs_noise_index and idx_query from SGE_TASK_ID (convert to 0-based indexing)
# Total jobs = 3 seeds × 13 obs_noise × 25 queries = 975
task_index=$((SGE_TASK_ID - 1))
seed_index=$((task_index / (N_OBS_NOISE * N_QUERY)))
remaining=$((task_index % (N_OBS_NOISE * N_QUERY)))
obs_noise_index=$((remaining / N_QUERY))
idx_query=$((remaining % N_QUERY))

# Get the seed and obs_noise from the arrays
seed=${SEEDS[$seed_index]}
obs_noise=${OBS_NOISE[$obs_noise_index]}

echo "SGE_TASK_ID: ${SGE_TASK_ID}"
echo "tda_method: ${tda_method}"
echo "seed: ${seed}"
echo "seed_index: ${seed_index}"
echo "idx_query: ${idx_query}"
echo "obs_noise: ${obs_noise}"
echo "obs_noise_index: ${obs_noise_index}"
echo "subset_size: ${SUBSET_SIZE}"
echo "same_class_selection: ${SAME_CLASS_SELECTION}"

source $HOME/miniconda3/bin/activate tda
cd $HOME/workspace_new/bayesian-data-attribution/scripts_tda/

command="python tda_brittleness_bert_tune.py \
            --tda_method=\"${tda_method}\" \
            --temp_save_dir=\"${TEMP_SAVE_DIR}\" \
            --idx_query=\"${idx_query}\" \
            --proj_max_batch_size=\"${PROJ_MAX_BATCH_SIZE}\" \
            --obs_noise=\"${obs_noise}\" \
            --seed=\"${seed}\" \
            --subset_size=\"${SUBSET_SIZE}\""

# Add same_class_selection flag if it's set to true
if [ "$SAME_CLASS_SELECTION" = "true" ]; then
    command="$command --same_class_selection"
fi
echo ${command}

eval $command
