import os
import sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process.kernels import RBF
from itertools import combinations

from helper import tda_mi_obj1, tda_mi_obj2


def find_argmax_scores(scores, label_combinations, precision=6):
    """
    Find the label combinations with the highest score, considering numerical precision.
    
    Args:
        scores: List of float scores
        label_combinations: List of corresponding label combinations (tuples)
        precision: Number of decimal places to consider for comparison
    
    Returns:
        List of label combinations with the highest score
    """
    # Round scores to specified precision
    rounded_scores = [round(score, precision) for score in scores]
    max_score = max(rounded_scores)
    
    # Find all combinations that achieve the maximum score
    max_indices = [i for i, score in enumerate(rounded_scores) if score == max_score]
    return [label_combinations[i] for i in max_indices]


def get_all_combinations(n_train, labels, subset_size):
    """
    Generate all possible combinations of indices and labels for a given subset size.
    
    Args:
        n_train: Number of training points
        labels: List of labels corresponding to training points
        subset_size: Size of the subset to generate combinations for
        
    Returns:
        tuple: (list of index combinations, list of label combinations)
        Each combination is a tuple of indices/labels
    """
    indices = list(range(n_train))
    
    # Get all possible combinations of indices
    index_combinations = list(combinations(indices, subset_size))
    
    # Convert index combinations to label combinations
    label_combinations = [tuple(labels[i] for i in combo) for combo in index_combinations]
    
    return index_combinations, label_combinations


##### Data construction #####
x_test = np.zeros((1,2))

p0 = x_test[0] # use as "center" for constructing dataset by polar coords (kamil thought experiment)

x_train = []

radius = 1

# point A
angle = 3*np.pi/16
x = p0[0] + radius * np.cos(angle)
y = p0[1] + radius * np.sin(angle)
x_train.append(np.array([x, y]))

# point B
angle = 5*np.pi/16
x = p0[0] + radius * np.cos(angle)
y = p0[1] + radius * np.sin(angle)
x_train.append(np.array([x, y]))

# point C
radius = 2
angle = np.pi*5/4
x = p0[0] + radius * np.cos(angle)
y = p0[1] + radius * np.sin(angle)
x_train.append(np.array([x, y]))

x_train = np.array(x_train)

# Labes the points (in construction order)
labels = ['A', 'B', 'C']

# # Sanity check -- compute L2 norms between test point and each training point
# print("\nL2 norms between test point and training points:")
# for i, label in enumerate(labels):
#     l2_norm = np.linalg.norm(x_test[0] - x_train[i])
#     print(f"Distance to point {label}: {l2_norm:.4f}")


##### Plotting #####
# %%
fig, ax = plt.subplots(1,1, figsize=(8, 8))

ax.scatter(x_train[:, 0], x_train[:, 1], c='blue', s=100)
ax.scatter(x_test[:, 0], x_test[:, 1], c='red', s=100)

# Add LaTeX annotation for test point
ax.annotate(r'$x_{\text{test}}$',
            (x_test[0, 0], x_test[0, 1]),
            xytext=(5, 5),  # Offset the label slightly
            textcoords='offset points',
            fontsize=12,
            fontweight='bold')

for i, label in enumerate(labels):
    ax.annotate(label, 
                (x_train[i, 0], x_train[i, 1]),
                xytext=(5, 5),  # Offset the label slightly
                textcoords='offset points',
                fontsize=12,
                fontweight='bold')

ax.grid(True)
ax.set_aspect('equal')
ax.set_xlabel(r'$x_0$')
ax.set_ylabel(r'$x_1$')


def generate_table_data(obs_noise, kernel):
    subset_sizes = list(range(1, len(x_train) + 1))
    table = {"Criterion 1": [], "Criterion 2": []}
    for subset_size in subset_sizes:
        index_combinations, label_combinations = get_all_combinations(len(x_train), labels, subset_size)
        scores1 = []
        scores2 = []
        for indices in index_combinations:
            score1 = tda_mi_obj1(x_train, x_test, list(indices), obs_noise, kernel)
            score2 = tda_mi_obj2(x_train, x_test, list(indices), obs_noise, kernel)
            scores1.append(score1['score'])  # Extract just the score value
            scores2.append(score2['score'])  # Extract just the score value
        best_combos1 = find_argmax_scores(scores1, label_combinations)
        best_combos2 = find_argmax_scores(scores2, label_combinations)
        best_combo1_str = ", ".join(f"({','.join(combo)})" for combo in best_combos1)
        best_combo2_str = ", ".join(f"({','.join(combo)})" for combo in best_combos2)
        table["Criterion 1"].append(best_combo1_str)
        table["Criterion 2"].append(best_combo2_str)
    return subset_sizes, table

def print_table(subset_sizes, table):
    # Calculate column widths based on content
    col_widths = [max(len("Subset size"), len("Criterion 1"), len("Criterion 2"))]  # Width for first column
    for i, s in enumerate(subset_sizes):
        max_cell_len = max(len(str(s)),
                           len(table["Criterion 1"][i]),
                           len(table["Criterion 2"][i]))
        col_widths.append(max_cell_len)

    # Build separator line
    sep_line = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"

    # Print header
    header = ["Subset size"] + [str(s) for s in subset_sizes]
    header_str = "|" + "|".join(f" {cell:^{width}} " for cell, width in zip(header, col_widths)) + "|"
    print(sep_line)
    print(header_str)
    print(sep_line)

    # Print data rows
    for criterion in ["Criterion 1", "Criterion 2"]:
        row = [criterion] + table[criterion]
        row_str = "|" + "|".join(f" {cell:^{width}} " for cell, width in zip(row, col_widths)) + "|"
        print(row_str)
    print(sep_line)


##### Main #####
# %%
length_scale = 1
kernel = RBF(length_scale, "fixed")

obs_noise = 0.
subset_sizes, table = generate_table_data(obs_noise, kernel)
print('Observation noise: ', obs_noise)
print_table(subset_sizes, table)

for obs_noise in [0.1, 1., 10, 1000]:
    subset_sizes, table = generate_table_data(obs_noise, kernel) 
    print('Observation noise: ', obs_noise)
    print_table(subset_sizes, table)

obs_noise = 0.
print('Observation noise: ', obs_noise)

#### Closer look at component entropies
# Print detailed scores for subset size 2 under Criterion 1
print("\nDetailed scores for subset size 2 under Criterion 1:")
index_combinations, label_combinations = get_all_combinations(len(x_train), labels, 2)
for i, indices in enumerate(index_combinations):
    combo_str = "".join(labels[i] for i in indices)
    score_dict = tda_mi_obj1(x_train, x_test, list(indices), obs_noise, kernel)
    print(f"\nCombination {combo_str}:")
    print(f"  Score: {score_dict['score']:.6f}")
    print(f"  Prior entropy: {score_dict['prior_entropy']:.6f}")
    print(f"  Posterior entropy: {score_dict['post_entropy']:.6f}")

print("\nDetailed scores for subset size 1 under Criterion 2:")
index_combinations, label_combinations = get_all_combinations(len(x_train), labels, 1)
for i, indices in enumerate(index_combinations):
    combo_str = "".join(labels[i] for i in indices)
    score_dict = tda_mi_obj2(x_train, x_test, list(indices), obs_noise, kernel)
    print(f"\nCombination {combo_str}:")
    print(f"  Score: {score_dict['score']:.6f}")
    print(f"  Posterior entropy (all): {score_dict['post_all_entropy']:.6f}")
    print(f"  Posterior entropy (rest): {score_dict['post_rest_entropy']:.6f}")