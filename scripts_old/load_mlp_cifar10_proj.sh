#!/bin/bash

# Activate conda environment
source /opt/conda/etc/profile.d/conda.sh
conda activate tda

# Get the project root directory (parent of the directory containing this script)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Change to project root directory to ensure Python script can be found
cd "$PROJECT_ROOT"

# Set number of repeats (tweakable)
N_REPEATS=10

# Fixed seed
SEED=1234

# Fixed parameters for this sweep
PARAMETERIZATION="ntk"           # fixed: ntk
MODEL_TRAIN_OR_INIT="train"      # fixed: train  
OBS_NOISE_LOGSPACE=3            # fixed: 1e-3 (logspace: -3)
PRECISION="double"               # choices: 'single', 'double'

# Create output directory structure
SCRIPT_NAME=$(basename "$0" .sh)
OUTPUT_DIR="${PROJECT_ROOT}/out/${SCRIPT_NAME}_${PARAMETERIZATION}_${MODEL_TRAIN_OR_INIT}"

# Parameter ranges for sweep
SUBSET_SIZE_RANGE=(1 2 5 10 22 46 100)
EMBEDDING_DIM_RANGE=(1000 2000 3000 4000 5000 6000 7000 8000 9000 10000)
PROJ_DIST_RANGE=("gauss" "rademacher")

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
    local subset_size=$1
    local embedding_dim=$2
    local proj_dist=$3
    local gpu_id=$4
    
    # Create output directory structure: embed_dim_{embedding_dim}/{proj_dist}
    local job_output_dir="${OUTPUT_DIR}/embed_dim_${embedding_dim}/${proj_dist}"
    mkdir -p "$job_output_dir"
    
    local output_file="${job_output_dir}/subset_size_${subset_size}_obs_noise_${OBS_NOISE_LOGSPACE}_gpu_${gpu_id}.txt"
    
    echo "Starting job: subset_size=${subset_size}, embedding_dim=${embedding_dim}, proj_dist=${proj_dist}, obs_noise_logspace=${OBS_NOISE_LOGSPACE}, n_repeats=${N_REPEATS}, GPU=${gpu_id}"
    
    # Build the command
    local cmd="CUDA_VISIBLE_DEVICES=$gpu_id python scripts_old/mlp/load_mlp_cifar10_proj.py \
        --obs_noise_logspace \"$OBS_NOISE_LOGSPACE\" \
        --subset_size \"$subset_size\" \
        --n_repeats \"$N_REPEATS\" \
        --parameterization \"$PARAMETERIZATION\" \
        --model_train_or_init \"$MODEL_TRAIN_OR_INIT\" \
        --embedding_dim \"$embedding_dim\" \
        --proj_dist \"$proj_dist\" \
        --seed \"$SEED\" \
        --precision \"$PRECISION\""
    
    cmd="$cmd > \"$output_file\" 2>&1"
    
    eval $cmd
    
    echo "Completed job: subset_size=${subset_size}, embedding_dim=${embedding_dim}, proj_dist=${proj_dist}, obs_noise_logspace=${OBS_NOISE_LOGSPACE}, n_repeats=${N_REPEATS}, GPU=${gpu_id}"
}

# Run the parameter sweep
for subset_size in "${SUBSET_SIZE_RANGE[@]}"; do
    for embedding_dim in "${EMBEDDING_DIM_RANGE[@]}"; do
        for proj_dist in "${PROJ_DIST_RANGE[@]}"; do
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
            run_job "$subset_size" "$embedding_dim" "$proj_dist" "$gpu_id" &
            job_pid=$!
            
            # Track the job and its GPU
            JOB_GPU_MAP[$job_pid]=$gpu_id
            
            echo "Assigned job (PID: $job_pid) to GPU $gpu_id"
        done
    done
done

# Wait for all remaining jobs to complete
wait

echo "All jobs completed!"
echo "Results saved in: $OUTPUT_DIR" 