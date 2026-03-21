#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -jc gpu-container_g1.24h
#$ -ac d=nvcr-cuda-11.8.0-ubuntu20.04
#$ -t 1-39

# raiden initializations
. /fefs/opt/dgx/env_set/nvcr-cuda11.8.0-cudnn8-ubuntu20.04.sh
export MY_PROXY_URL="http://10.1.10.1:8080/"
export HTTP_PROXY=$MY_PROXY_URL
export HTTPS_PROXY=$MY_PROXY_URL
export FTP_PROXY=$MY_PROXY_URL
export http_proxy=$MY_PROXY_URL
export https_proxy=$MY_PROXY_URL
export ftp_proxy=$MY_PROXY_URL

# Check if tda_method argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <tda_method>"
    echo "Example: $0 infogain"
    echo "Available methods: infogain, infogain_approx, infoloss"
    exit 1
fi

# Get tda_method from command line argument
tda_method="$1"

# Validate method
if [[ "$tda_method" != "infogain" && "$tda_method" != "infogain_approx" && "$tda_method" != "infoloss" ]]; then
    echo "Error: tda_method must be one of infogain, infogain_approx, infoloss (got '$tda_method')"
    exit 1
fi

DATASET="cifar10"
SEEDS=(1071 6637 3918)  # First 3 seeds from tda_coreset.sh
OBS_NOISE=(1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1e0 1e1 1e2 1e3 1e4 1e5 1e6)

PROJ_MAX_BATCH_SIZE=16  # on DGX nodes
TEMP_SAVE_DIR="/home/dharmesh/scratch/"

# Configuration for job array: 3 seeds x 13 obs_noise values = 39 tasks
N_OBS_NOISE=${#OBS_NOISE[@]}

# Calculate seed_index and obs_noise_index from SGE_TASK_ID (convert to 0-based indexing)
task_index=$((SGE_TASK_ID - 1))
seed_index=$((task_index / N_OBS_NOISE))
obs_noise_index=$((task_index % N_OBS_NOISE))

seed=${SEEDS[$seed_index]}
obs_noise=${OBS_NOISE[$obs_noise_index]}

echo "SGE_TASK_ID:      ${SGE_TASK_ID}"
echo "tda_method:       ${tda_method}"
echo "dataset:          ${DATASET}"
echo "seed:             ${seed}"
echo "seed_index:       ${seed_index}"
echo "obs_noise:        ${obs_noise}"
echo "obs_noise_index:  ${obs_noise_index}"

source $HOME/miniconda3/bin/activate tda
cd $HOME/workspace_new/bayesian-data-attribution/scripts_coreset/

command="python tda_coreset_tune.py \
            --tda_method=\"${tda_method}\" \
            --dataset=\"${DATASET}\" \
            --seed=\"${seed}\" \
            --temp_save_dir=\"${TEMP_SAVE_DIR}\" \
            --proj_max_batch_size=\"${PROJ_MAX_BATCH_SIZE}\" \
            --obs_noise=\"${obs_noise}\""

echo ${command}
eval $command
