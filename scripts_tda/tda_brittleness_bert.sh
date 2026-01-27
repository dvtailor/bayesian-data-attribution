#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -jc gpu-container_g1.24h
#$ -ac d=nvcr-cuda-11.8.0-ubuntu20.04
#$ -t 1-250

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
    echo "Example: $0 random"
    exit 1
fi

# Get tda_method from command line argument
tda_method="$1"

# Set obs_noise based on tda_method
if [[ "$tda_method" == "infoloss" ]]; then
    obs_noise=1e0
elif [[ "$tda_method" == "infogain" || "$tda_method" == "infogain_approx" ]]; then
    obs_noise=1e-4
else
    obs_noise=1e-6
fi

# Set proj_dim based on tda_method
if [[ "$tda_method" == "infogain" || "$tda_method" == "infogain_approx" || "$tda_method" == "infoloss" ]]; then
    proj_dim=20480
elif [[ "$tda_method" == "trak" ]]; then
    # proj_dim=2048
    proj_dim=20480
else
    proj_dim=4096
fi

SEEDS=(1071 6637 3918 4420 5251)

PROJ_MAX_BATCH_SIZE=16 # on DGX nodes
TEMP_SAVE_DIR="/home/dharmesh/scratch/"
SAME_CLASS_SELECTION=true

# Configuration for job array
N_QUERY=50

# Calculate seed and idx_query from SGE_TASK_ID (convert to 0-based indexing)
task_index=$((SGE_TASK_ID - 1))
seed_index=$((task_index / N_QUERY))
idx_query=$((task_index % N_QUERY))

# Get the seed from the array
seed=${SEEDS[$seed_index]}

echo "SGE_TASK_ID: ${SGE_TASK_ID}"
echo "tda_method: ${tda_method}"
echo "seed: ${seed}"
echo "idx_query: ${idx_query}"
echo "same_class_selection: ${SAME_CLASS_SELECTION}"

source $HOME/miniconda3/bin/activate tda
cd $HOME/workspace_new/bayesian-data-attribution/scripts_tda/

command="python tda_brittleness_bert.py \
            --tda_method=\"${tda_method}\" \
            --temp_save_dir=\"${TEMP_SAVE_DIR}\" \
            --idx_query=\"${idx_query}\" \
            --proj_max_batch_size=\"${PROJ_MAX_BATCH_SIZE}\" \
            --obs_noise=\"${obs_noise}\" \
            --proj_dim=\"${proj_dim}\" \
            --seed=\"${seed}\""

# Add same_class_selection flag if it's set to true
if [ "$SAME_CLASS_SELECTION" = "true" ]; then
    command="$command --same_class_selection"
fi
echo ${command}

eval $command

