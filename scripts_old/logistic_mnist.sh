#!/bin/bash

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tda

# # Set thread count variable
# MAX_THREADS=8

# # Set environment variables for thread control
# export OMP_NUM_THREADS=$MAX_THREADS
# export OPENBLAS_NUM_THREADS=$MAX_THREADS
# export MKL_NUM_THREADS=$MAX_THREADS
# export VECLIB_MAXIMUM_THREADS=$MAX_THREADS
# export NUMEXPR_NUM_THREADS=$MAX_THREADS

# Get the project root directory (parent of the directory containing this script)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Change to project root directory to ensure Python script can be found
cd "$PROJECT_ROOT"

# Set this to true to use outlier test points, false for random test points
USE_TEST_POINT_OUTLIER=false

# Set number of repeats (tweakable)
N_REPEATS=10

# Feature type is now set from command line arguments (default: polynomial)
FEATURE_TYPE="rff"

# Create output directory structure
SCRIPT_NAME=$(basename "$0" .sh)

# Modify script name based on feature type
if [ "$FEATURE_TYPE" = "rff" ]; then
    OUTPUT_DIR="${PROJECT_ROOT}/out/${SCRIPT_NAME}_rff"
else
    OUTPUT_DIR="${PROJECT_ROOT}/out/${SCRIPT_NAME}"
fi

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
SUBSET_SIZE_RANGE=(1 2 5 10 22 46 100 215 464 1000)

# Function to run a single job
run_job() {
    local obs_noise=$1
    local subset_size=$2
    
    local output_file="${OUTPUT_DIR}/obs_noise_${obs_noise}_subset_size_${subset_size}.txt"
    
    echo "Starting job: obs_noise=${obs_noise}, subset_size=${subset_size}, test_point_outlier=${USE_TEST_POINT_OUTLIER}, n_repeats=${N_REPEATS}"
    
    # Build the command with conditional --test_point_outlier flag
    local cmd="python scripts_old/logistic/logistic_mnist.py \
        --obs_noise_logspace \"$obs_noise\" \
        --subset_size \"$subset_size\" \
        --n_repeats \"$N_REPEATS\" \
        --feature_type \"$FEATURE_TYPE\""
    
    if [ "$USE_TEST_POINT_OUTLIER" = true ]; then
        cmd="$cmd --test_point_outlier"
    fi
    
    cmd="$cmd > \"$output_file\" 2>&1"
    
    eval $cmd
    
    echo "Completed job: obs_noise=${obs_noise}, subset_size=${subset_size}, test_point_outlier=${USE_TEST_POINT_OUTLIER}, n_repeats=${N_REPEATS}"
}

# Counter for active jobs
active_jobs=0
max_jobs=5

# Run the parameter sweep
for obs_noise in "${OBS_NOISE_RANGE[@]}"; do
    for subset_size in "${SUBSET_SIZE_RANGE[@]}"; do
        # Wait if we've reached the maximum number of parallel jobs
        while [ $active_jobs -ge $max_jobs ]; do
            wait -n
            active_jobs=$((active_jobs - 1))
        done
        
        # Start the job in background
        run_job "$obs_noise" "$subset_size" &
        active_jobs=$((active_jobs + 1))
    done
done

# Wait for all remaining jobs to complete
wait

echo "All jobs completed!"
echo "Results saved in: $OUTPUT_DIR" 