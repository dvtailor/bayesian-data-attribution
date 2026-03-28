#!/bin/bash

# Activate conda environment
source /opt/conda/etc/profile.d/conda.sh
conda activate tda

# Get the project root directory (parent of the directory containing this script)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Change to project root directory to ensure Python script can be found
cd "$PROJECT_ROOT"

# Create output directory structure
SCRIPT_NAME=$(basename "$0" .sh)
OUTPUT_DIR="${PROJECT_ROOT}/out/${SCRIPT_NAME}"

# Check if output directory already exists
if [ -d "$OUTPUT_DIR" ]; then
    echo "Warning: Output directory '$OUTPUT_DIR' already exists."
    echo "Overwriting existing results..."
    rm -rf "$OUTPUT_DIR"
fi

mkdir -p "$OUTPUT_DIR"

# Generate 5 random seeds
SEEDS=(1234 5678 9012 3456 7890)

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
    local seed=$1
    local gpu_id=$2
    
    local output_file="${OUTPUT_DIR}/seed_${seed}_gpu_${gpu_id}.txt"
    
    echo "Starting job: seed=${seed}, GPU=${gpu_id}"
    
    # Set CUDA_VISIBLE_DEVICES to use specific GPU
    CUDA_VISIBLE_DEVICES=$gpu_id python scripts_old/mlp/train_mlp_cifar10.py \
        --seed "$seed" \
        > "$output_file" 2>&1
    
    echo "Completed job: seed=${seed}, GPU=${gpu_id}"
}

# Run the jobs
for seed in "${SEEDS[@]}"; do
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
    run_job "$seed" "$gpu_id" &
    job_pid=$!
    
    # Track the job and its GPU
    JOB_GPU_MAP[$job_pid]=$gpu_id
    
    echo "Assigned job (PID: $job_pid) to GPU $gpu_id"
done

# Wait for all remaining jobs to complete
wait

echo "All jobs completed!"
echo "Results saved in: $OUTPUT_DIR"
