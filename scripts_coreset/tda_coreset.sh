#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -jc gpu-container_g1.24h
#$ -ac d=nvcr-cuda-11.8.0-ubuntu20.04
#$ -t 1-5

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
    echo "Usage: $0 <tda_method> [class_balanced]"
    echo "Example: $0 trak true"
    echo "Available methods: random, trak, kroninfluence, infogain, infogain_approx, infoloss, repsim, tracin"
    echo "class_balanced: true/false (only for trak, kroninfluence, repsim, and tracin; default: false)"
    exit 1
fi

# Get tda_method from command line argument
tda_method="$1"
CLASS_BALANCED="${2:-false}"
DATASET="cifar10"

# Set obs_noise based on tda_method
if [ "${tda_method}" == "infoloss" ]; then
    obs_noise=1e4
elif [ "${tda_method}" == "infogain" ]; then
    obs_noise=1e3
elif [ "${tda_method}" == "infogain_approx" ]; then
    obs_noise=1e5
else
    obs_noise=1e5
fi

SEEDS=(1071 6637 3918 4420 5251)

PROJ_MAX_BATCH_SIZE=16 # on DGX nodes
TEMP_SAVE_DIR="/home/dharmesh/scratch/"
KRONINFLUENCE_TRAIN_BATCH_SIZE=512

# Get seed from SGE_TASK_ID (convert to 0-based indexing)
seed_index=$((SGE_TASK_ID - 1))
seed=${SEEDS[$seed_index]}

echo "SGE_TASK_ID: ${SGE_TASK_ID}"
echo "tda_method: ${tda_method}"
echo "dataset: ${DATASET}"
echo "seed: ${seed}"
echo "obs_noise: ${obs_noise}"
echo "class_balanced: ${CLASS_BALANCED}"

source $HOME/miniconda3/bin/activate tda
cd $HOME/workspace_new/bayesian-data-attribution/scripts_coreset/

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

echo ${command}

eval $command

