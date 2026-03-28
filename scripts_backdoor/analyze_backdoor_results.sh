#!/bin/bash

# Script to analyze TDA results for backdoor CIFAR-10 evaluation
# Usage: ./analyze_backdoor_results.sh <tda_method>

# Check if jq is available
if ! command -v jq &> /dev/null; then
    echo "Error: jq is required but not installed. Please install jq first."
    exit 1
fi

# Check if bc is available
if ! command -v bc &> /dev/null; then
    echo "Error: bc is required but not installed. Please install bc first."
    exit 1
fi

# Parse command line arguments
if [ $# -ne 1 ]; then
    echo "Usage: $0 <tda_method>"
    echo "Example: $0 random"
    echo "Example: $0 trak"
    echo ""
    echo "Available TDA methods: random, trak, trak_noq, kroninfluence, repsim, tracin, infogain, infogain_approx, infoloss"
    exit 1
fi

TDA_METHOD="$1"

# Get absolute paths based on script location
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RESULTS_DIR="${PROJECT_ROOT}/results_backdoor_main"
RESULTS_FILE="${RESULTS_DIR}/backdoor_cifar10.jsonl"

# Check if results file exists
if [ ! -f "$RESULTS_FILE" ]; then
    echo "Error: Results file not found at $RESULTS_FILE"
    exit 1
fi

echo "============================================="
echo "BACKDOOR CIFAR-10 TDA Results Analysis"
echo "============================================="
echo "TDA Method: $TDA_METHOD"
echo "Results file: $RESULTS_FILE"
echo ""

# Get all available seeds for the specified TDA method
available_seeds=$(jq -r "select(.tda_method == \"$TDA_METHOD\") | .seed" "$RESULTS_FILE" | sort -n | uniq)

# Expected N_QUERY from backdoor_cifar10.sh configuration
EXPECTED_N_QUERY=100

if [ -z "$available_seeds" ]; then
    echo "No records found for tda_method='$TDA_METHOD'"
    echo ""
    echo "Available TDA methods in the data:"
    jq -r '.tda_method' "$RESULTS_FILE" | sort -u
    exit 0
fi

echo "Available seeds: $(echo $available_seeds | tr '\n' ' ')"
echo ""

# Arrays to store seed-averaged recall and MRR values
seed_recalls=()
seed_mrrs=()

# Process each seed
echo "Individual Seed Results:"
echo "========================"

for seed in $available_seeds; do
    echo "Seed: $seed"
    echo "----------"
    
    # Filter records for this seed and method
    filtered_records=$(jq -r "select(.tda_method == \"$TDA_METHOD\" and .seed == $seed)" "$RESULTS_FILE")
    
    # Count total matching records
    total_count=$(echo "$filtered_records" | jq -s 'length')
    
    echo "Expected N_QUERY: $EXPECTED_N_QUERY"
    echo "Actual records found: $total_count"
    
    if [ "$total_count" -eq 0 ]; then
        echo "No records found for this seed"
        echo ""
        continue
    fi
    
    # Calculate average recall and MRR for this seed
    avg_recall=$(echo "$filtered_records" | jq -s 'map(.attribution_results.recall_at_k) | add / length')
    avg_mrr=$(echo "$filtered_records" | jq -s 'map(.attribution_results.mrr_at_k) | add / length')
    
    # Format to reasonable precision
    avg_recall_formatted=$(printf "%.6f" "$avg_recall")
    avg_mrr_formatted=$(printf "%.6f" "$avg_mrr")
    
    echo "Average Recall@K: $avg_recall_formatted"
    echo "Average MRR@K: $avg_mrr_formatted"
    
    # Store values for overall aggregation
    seed_recalls+=($avg_recall)
    seed_mrrs+=($avg_mrr)
    
    # Show completion status
    if [ "$total_count" -eq "$EXPECTED_N_QUERY" ]; then
        status="✓ Complete"
    elif [ "$total_count" -lt "$EXPECTED_N_QUERY" ]; then
        missing=$((EXPECTED_N_QUERY - total_count))
        missing_percentage=$(printf "%.2f" "$(echo "scale=6; $missing * 100 / $EXPECTED_N_QUERY" | bc -l)")
        status="⚠ Incomplete: Missing $missing records ($missing_percentage%)"
    else
        extra=$((total_count - EXPECTED_N_QUERY))
        status="⚠ Extra: $extra more records than expected"
    fi
    echo "Status: $status"
    echo ""
done

# Calculate aggregated statistics
echo "Aggregated Statistics:"
echo "======================"

if [ ${#seed_recalls[@]} -eq 0 ]; then
    echo "No valid results to aggregate"
else
    echo "Number of seeds: ${#seed_recalls[@]}"
    
    # Calculate mean recall
    recall_sum=0
    for r in "${seed_recalls[@]}"; do
        recall_sum=$(echo "scale=10; $recall_sum + $r" | bc -l)
    done
    mean_recall=$(echo "scale=10; $recall_sum / ${#seed_recalls[@]}" | bc -l)
    mean_recall_formatted=$(printf "%.6f" "$mean_recall")
    
    # Calculate mean MRR
    mrr_sum=0
    for m in "${seed_mrrs[@]}"; do
        mrr_sum=$(echo "scale=10; $mrr_sum + $m" | bc -l)
    done
    mean_mrr=$(echo "scale=10; $mrr_sum / ${#seed_mrrs[@]}" | bc -l)
    mean_mrr_formatted=$(printf "%.6f" "$mean_mrr")
    
    # Calculate standard error for recall
    if [ ${#seed_recalls[@]} -gt 1 ]; then
        # Calculate variance for recall
        recall_sum_sq_diff=0
        for r in "${seed_recalls[@]}"; do
            diff=$(echo "scale=10; $r - $mean_recall" | bc -l)
            sq_diff=$(echo "scale=10; $diff * $diff" | bc -l)
            recall_sum_sq_diff=$(echo "scale=10; $recall_sum_sq_diff + $sq_diff" | bc -l)
        done
        recall_variance=$(echo "scale=10; $recall_sum_sq_diff / (${#seed_recalls[@]} - 1)" | bc -l)  # Sample variance
        recall_std_dev=$(echo "scale=10; sqrt($recall_variance)" | bc -l)
        recall_std_error=$(echo "scale=10; $recall_std_dev / sqrt(${#seed_recalls[@]})" | bc -l)
        recall_std_error_formatted=$(printf "%.6f" "$recall_std_error")
        
        # Calculate variance for MRR
        mrr_sum_sq_diff=0
        for m in "${seed_mrrs[@]}"; do
            diff=$(echo "scale=10; $m - $mean_mrr" | bc -l)
            sq_diff=$(echo "scale=10; $diff * $diff" | bc -l)
            mrr_sum_sq_diff=$(echo "scale=10; $mrr_sum_sq_diff + $sq_diff" | bc -l)
        done
        mrr_variance=$(echo "scale=10; $mrr_sum_sq_diff / (${#seed_mrrs[@]} - 1)" | bc -l)  # Sample variance
        mrr_std_dev=$(echo "scale=10; sqrt($mrr_variance)" | bc -l)
        mrr_std_error=$(echo "scale=10; $mrr_std_dev / sqrt(${#seed_mrrs[@]})" | bc -l)
        mrr_std_error_formatted=$(printf "%.6f" "$mrr_std_error")
        
        echo "Recall@K Mean ± SE: $mean_recall_formatted ± $recall_std_error_formatted"
        echo "MRR@K Mean ± SE: $mean_mrr_formatted ± $mrr_std_error_formatted"
    else
        echo "Standard error: N/A (only one seed)"
        echo "Recall@K Mean ± SE: $mean_recall_formatted ± N/A"
        echo "MRR@K Mean ± SE: $mean_mrr_formatted ± N/A"
    fi
fi

echo ""
echo "Analysis completed!"
