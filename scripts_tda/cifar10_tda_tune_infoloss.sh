#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -jc gpub-container_g1.24h
#$ -ac d=nvcr-cuda-11.8.0-ubuntu20.04
#$ -t 1-60

# raiden initializations
. /fefs/opt/dgx/env_set/nvcr-cuda11.8.0-cudnn8-ubuntu20.04.sh
export MY_PROXY_URL="http://10.1.10.1:8080/"
export HTTP_PROXY=$MY_PROXY_URL
export HTTPS_PROXY=$MY_PROXY_URL
export FTP_PROXY=$MY_PROXY_URL
export http_proxy=$MY_PROXY_URL
export https_proxy=$MY_PROXY_URL
export ftp_proxy=$MY_PROXY_URL

###### CHANGE THIS ######
tda_method="infoloss"
seed=${1:-1071}
SUBSET_SIZE=500
##########################

# OBS_NOISE=(1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1e0 1e1 1e2 1e3 1e4 1e5 1e6)
OBS_NOISE=(1e7 1e8 1e9)

PROJ_MAX_BATCH_SIZE=16 # on DGX nodes
TEMP_SAVE_DIR="/home/dharmesh/scratch/"

# Configuration for job array
N_QUERY=20 #50

# Calculate obs_noise_index and idx_query from SGE_TASK_ID (convert to 0-based indexing)
task_index=$((SGE_TASK_ID - 1))
obs_noise_index=$((task_index / N_QUERY))
idx_query=$((task_index % N_QUERY))

# Get the obs_noise from the array
obs_noise=${OBS_NOISE[$obs_noise_index]}

echo "SGE_TASK_ID: ${SGE_TASK_ID}"
echo "tda_method: ${tda_method}"
echo "seed: ${seed}"
echo "idx_query: ${idx_query}"
echo "obs_noise: ${obs_noise}"
echo "obs_noise_index: ${obs_noise_index}"

source $HOME/miniconda3/bin/activate tda
cd $HOME/workspace_new/bayesian-data-attribution/scripts_tda/

command="python cifar10_tda_tune.py \
            --tda_method=\"${tda_method}\" \
            --temp_save_dir=\"${TEMP_SAVE_DIR}\" \
            --idx_query=\"${idx_query}\" \
            --proj_max_batch_size=\"${PROJ_MAX_BATCH_SIZE}\" \
            --obs_noise=\"${obs_noise}\" \
            --seed=\"${seed}\" \
            --subset_size=\"${SUBSET_SIZE}\""
echo ${command}

eval $command