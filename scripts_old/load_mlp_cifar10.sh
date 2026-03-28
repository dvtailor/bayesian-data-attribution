#!/bin/bash

# Activate conda environment
source /opt/conda/etc/profile.d/conda.sh
conda activate tda

# Get the project root directory (parent of the directory containing this script)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Change to project root directory to ensure Python script can be found
cd "$PROJECT_ROOT"

# Set this to true to use outlier test points, false for random test points
USE_TEST_POINT_OUTLIER=false

# Set number of repeats (tweakable)
N_REPEATS=10

# Parse command line arguments
# if [ "$#" -ne 2 ]; then
#     echo "Usage: $0 <parameterization> <model_train_or_init>"
#     echo "  parameterization: 'standard' or 'ntk'"
#     echo "  model_train_or_init: 'train' or 'init'"
#     exit 1
# fi

# PARAMETERIZATION="$1"
# MODEL_TRAIN_OR_INIT="$2"

# Validate arguments
# if [[ "$PARAMETERIZATION" != "standard" && "$PARAMETERIZATION" != "ntk" ]]; then
#     echo "Error: parameterization must be 'standard' or 'ntk'"
#     exit 1
# fi

# if [[ "$MODEL_TRAIN_OR_INIT" != "train" && "$MODEL_TRAIN_OR_INIT" != "init" ]]; then
#     echo "Error: model_train_or_init must be 'train' or 'init'"
#     exit 1
# fi

# Fixed seed
SEED=1234

# MLP-specific parameters (tweakable)
PARAMETERIZATION="standard"  # choices: 'standard', 'ntk'
MODEL_TRAIN_OR_INIT="train"  # choices: 'train', 'init'
PRECISION="double"           # choices: 'single', 'double'

# Create output directory structure
SCRIPT_NAME=$(basename "$0" .sh)
OUTPUT_DIR="${PROJECT_ROOT}/out/${SCRIPT_NAME}_${PARAMETERIZATION}_${MODEL_TRAIN_OR_INIT}"

# Create subdirectory based on test_point_outlier setting
if [ "$USE_TEST_POINT_OUTLIER" = true ]; then
    OUTPUT_DIR="${OUTPUT_DIR}/test_point_outlier"
else
    OUTPUT_DIR="${OUTPUT_DIR}/test_point_random"
fi

# Check if output directory already exists
if [ -d "$OUTPUT_DIR" ]; then
    echo "Warning: Output directory '$OUTPUT_DIR' already exists."
    echo "Overwriting existing results..."
    rm -rf "$OUTPUT_DIR"
fi

mkdir -p "$OUTPUT_DIR"

# Parameter ranges
OBS_NOISE_RANGE=(6 5 4 3 2 1 0 -1 -2 -3 -4 -5 -6)
SUBSET_SIZE_RANGE=(1 2 5 10 22 46 100)

# Automatically detect number of available GPUs
if command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
    echo "Detected $NUM_GPUS GPU(s)"
else
    echo "nvidia-smi not found, defaulting to 1 GPU"
    NUM_GPUS=1
fi

# Array to track available GPUs (1 = available, 0 = busy)
declare -a GPU_AVAILABLE
for ((i=0; i<NUM_GPUS; i++)); do
    GPU_AVAILABLE[$i]=1
done

# Array to track job PIDs and their assigned GPUs
declare -A JOB_GPU_MAP

# Function to get next available GPU
get_available_gpu() {
    for ((i=0; i<NUM_GPUS; i++)); do
        if [ ${GPU_AVAILABLE[$i]} -eq 1 ]; then
            echo $i
            return
        fi
    done
    echo -1  # No GPU available
}

# Function to wait for a GPU to become available
wait_for_gpu() {
    while true; do
        # Check if any jobs have finished
        for pid in "${!JOB_GPU_MAP[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                # Job finished, mark its GPU as available
                local gpu_id=${JOB_GPU_MAP[$pid]}
                GPU_AVAILABLE[$gpu_id]=1
                unset JOB_GPU_MAP[$pid]
                echo "GPU $gpu_id is now available (job $pid finished)"
                return
            fi
        done
        sleep 0.1  # Short sleep to avoid busy waiting
    done
}

# Function to run a single job
run_job() {
    local obs_noise=$1
    local subset_size=$2
    local gpu_id=$3
    
    local output_file="${OUTPUT_DIR}/obs_noise_${obs_noise}_subset_size_${subset_size}_gpu_${gpu_id}.txt"
    
    echo "Starting job: obs_noise=${obs_noise}, subset_size=${subset_size}, test_point_outlier=${USE_TEST_POINT_OUTLIER}, n_repeats=${N_REPEATS}, GPU=${gpu_id}"
    
    # Build the command with conditional --test_point_outlier flag
    local cmd="CUDA_VISIBLE_DEVICES=$gpu_id python scripts_old/mlp/load_mlp_cifar10.py \
        --obs_noise_logspace \"$obs_noise\" \
        --subset_size \"$subset_size\" \
        --n_repeats \"$N_REPEATS\" \
        --parameterization \"$PARAMETERIZATION\" \
        --model_train_or_init \"$MODEL_TRAIN_OR_INIT\" \
        --seed \"$SEED\" \
        --precision \"$PRECISION\""
    
    if [ "$USE_TEST_POINT_OUTLIER" = true ]; then
        cmd="$cmd --test_point_outlier"
    fi
    
    cmd="$cmd > \"$output_file\" 2>&1"
    
    eval $cmd
    
    echo "Completed job: obs_noise=${obs_noise}, subset_size=${subset_size}, test_point_outlier=${USE_TEST_POINT_OUTLIER}, n_repeats=${N_REPEATS}, GPU=${gpu_id}"
}

# Run the parameter sweep
for obs_noise in "${OBS_NOISE_RANGE[@]}"; do
    for subset_size in "${SUBSET_SIZE_RANGE[@]}"; do
        # Get an available GPU
        gpu_id=$(get_available_gpu)
        
        # If no GPU available, wait for one
        if [ $gpu_id -eq -1 ]; then
            echo "All GPUs busy, waiting for one to become available..."
            wait_for_gpu
            gpu_id=$(get_available_gpu)
        fi
        
        # Mark GPU as busy
        GPU_AVAILABLE[$gpu_id]=0
        
        # Start the job in background
        run_job "$obs_noise" "$subset_size" "$gpu_id" &
        job_pid=$!
        
        # Track the job and its GPU
        JOB_GPU_MAP[$job_pid]=$gpu_id
        
        echo "Assigned job (PID: $job_pid) to GPU $gpu_id"
    done
done

# Wait for all remaining jobs to complete
wait

echo "All jobs completed!"
echo "Results saved in: $OUTPUT_DIR" 