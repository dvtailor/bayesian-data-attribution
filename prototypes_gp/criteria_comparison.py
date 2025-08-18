import os
import sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datetime import datetime
import numpy as np
from matplotlib import pyplot as plt
from sklearn.utils import shuffle
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct
from scipy.stats import pearsonr, spearmanr, chi2

from helper import tda_mi_obj1, tda_mi_obj2, tda_mi_obj2_cross_influence

seed = 18

def generate_data(n_samples_per_blob, n_features=5, mean1=0.1, mean2=0.8, rng=None):
    '''Synthetic data generation adapted from [Basu et. al., 2020]
        On Second-Order Group Influence Functions for Black-Box Predictions
    '''
    if rng is None:
        rng = np.random.default_rng(0)

    # Isotropic Gaussian blob stds uniformly sampled from [0, 1]
    std1 = np.sqrt(rng.random(n_features))
    std2 = np.sqrt(rng.random(n_features))

    # Generate samples using reparameterization trick
    z1 = rng.standard_normal((n_samples_per_blob, n_features))
    blob1 = z1 * std1 + mean1
    z2 = rng.standard_normal((n_samples_per_blob, n_features))
    blob2 = z2 * std2 + mean2

    # Stack and shuffle
    train_data = np.vstack([blob1, blob2])
    train_labels = np.array([0]*n_samples_per_blob + [1]*n_samples_per_blob)
    # Use rng to shuffle
    indices = np.arange(len(train_data))
    rng.shuffle(indices)
    train_data = train_data[indices]
    train_labels = train_labels[indices]

    return train_data, train_labels


def generate_test_point(n_features=5, mean1=0.1, mean2=0.8, outlier=False, rng=None):
    '''Generate a test point from one of the synthetic blobs, chosen by a coin flip.'''
    if rng is None:
        rng = np.random.default_rng(0)

    # Isotropic Gaussian blob stds uniformly sampled from [0, 1]
    std1 = np.sqrt(rng.random(n_features))
    std2 = np.sqrt(rng.random(n_features))

    # Coin flip: 0 for blob1, 1 for blob2
    blob_choice = rng.integers(2)
    if blob_choice == 0:
        mean = mean1
        std = std1
    else:
        mean = mean2
        std = std2

    test_label = blob_choice
    if not outlier:
        test_point = rng.standard_normal(n_features) * std + mean
    else:
        # rejection sampling to obtain outlier
        alpha = 0.01 # need to draw approx 1/alpha samples to get 1 outlier (so 100 for 0.01)
        max_samples = 1000
        threshold = chi2.ppf(1 - alpha, n_features)
        samples = rng.standard_normal((max_samples,n_features))

        dist = np.sum(samples**2, axis=-1)        
        mask = dist > threshold
        if np.any(mask):
            sample = samples[mask][0]
            test_point = sample * std + mean
        else: # if none satifsy then just obtain sample from wider Gaussian
            pp = 0.9 # 90% probability that the sample is an outlier
            k = chi2.ppf(1 - alpha, n_features) / chi2.ppf(1 - pp, n_features)
            test_point = rng.standard_normal(n_features) * std * np.sqrt(k) + mean

    return test_point, test_label


def construct_subset(n_samples, subset_size, train_labels, test_label, subset_construction_method='random', cross_influence_scores=None, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    if subset_construction_method == 'random':
        subset_indices = rng.choice(n_samples, size=subset_size, replace=False)
    elif subset_construction_method == 'random_within_class':
        subset_indices = rng.choice(np.where(train_labels == test_label)[0], size=subset_size, replace=False)
    elif subset_construction_method == 'cross_influence':
        if cross_influence_scores is None:
            raise ValueError("cross_influence_scores must be provided for 'cross_influence' method")
        subset_indices = np.argsort(cross_influence_scores)[-subset_size:]
    else:
        raise ValueError(f"Invalid subset construction method: {subset_construction_method}")

    return subset_indices


# Settings
obs_noise_lst = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
subset_construction_method = 'cross_influence' #'cross_influence' # 'random' # 'random_within_class'
test_point_outlier = True
n_samples = 100 # NB: this largely determines runtime to due to parametric GP fit
n_features = 25 #5
kernel_type = 'linear' # 'rbf'
rbf_lengthscale = 1.0
rbf_variance = 1.0
kernel = DotProduct(1.0, "fixed") if kernel_type == 'linear' else ConstantKernel(rbf_variance, "fixed") * RBF(rbf_lengthscale, "fixed")
subset_size_lower_prop = 0.01
subset_size_upper_prop = 0.25
n_subsets = 25
n_trials = 10 #5
n_reps_per_subset = 4

crit1_scores_all = dict()
crit2_scores_all = dict()

for i, obs_noise in enumerate(obs_noise_lst):
    rng = np.random.default_rng(seed)
    crit1_scores_reps = []
    crit2_scores_reps = []

    for _ in range(n_trials):
        crit1_scores = []
        crit2_scores = []

        train_data, train_labels = generate_data(n_samples // 2, n_features, rng=rng)
        subset_sizes_grid_prop = np.linspace(subset_size_lower_prop, subset_size_upper_prop, n_subsets)

        for subset_size_prop in subset_sizes_grid_prop:
            subset_size = int(subset_size_prop*n_samples)

            for _ in range(n_reps_per_subset):
                test_point, test_label = generate_test_point(n_features, rng=rng, outlier=test_point_outlier) # generate new test point each time
                test_point = test_point.reshape(1, -1)

                if subset_construction_method == 'cross_influence':
                    cross_influence_scores = tda_mi_obj2_cross_influence(train_data, test_point, obs_noise=obs_noise, kernel=kernel)
                else:
                    cross_influence_scores = None
                subset_indices = construct_subset(n_samples, subset_size, train_labels, test_label, subset_construction_method, cross_influence_scores, rng)

                crit1 = tda_mi_obj1(train_data, test_point, subset_indices, obs_noise=obs_noise, kernel=kernel)['score']
                crit2 = tda_mi_obj2(train_data, test_point, subset_indices, obs_noise=obs_noise, kernel=kernel)['score']
                crit1_scores.append(crit1)
                crit2_scores.append(crit2)

        crit1_scores_reps.append(np.array(crit1_scores)) 
        crit2_scores_reps.append(np.array(crit2_scores))
    
    crit1_scores_all[obs_noise] = np.array(crit1_scores_reps)
    crit2_scores_all[obs_noise] = np.array(crit2_scores_reps)

# --- Compute correlations for each obs_noise ---
pearson_corrs = dict()
spearman_corrs = dict()
for obs_noise in obs_noise_lst:
    pearson_corr_lst = []
    spearman_corr_lst = []
    for ii in range(n_trials):
        pearson_corr, _ = pearsonr(crit1_scores_all[obs_noise][ii], crit2_scores_all[obs_noise][ii])
        spearman_corr, _ = spearmanr(crit1_scores_all[obs_noise][ii], crit2_scores_all[obs_noise][ii])
        pearson_corr_lst.append(pearson_corr)
        spearman_corr_lst.append(spearman_corr)
    pearson_corrs[obs_noise] = np.array(pearson_corr_lst)
    spearman_corrs[obs_noise] = np.array(spearman_corr_lst)


# Create a main results directory and a unique subdirectory
# Format: results_gp/resMMDDHHMM (e.g., results_gp/res06071530)
res_dir = os.path.join(project_root, 'results_gp')
os.makedirs(res_dir, exist_ok=True)
timestamp = datetime.now().strftime('%m%d%H%M%S')
results_dir = os.path.join(res_dir, f'res{timestamp}')
os.makedirs(results_dir, exist_ok=True)

# --- Visualizing scatter section (last trial only)---
fig, axes = plt.subplots(1, len(obs_noise_lst), figsize=(5*len(obs_noise_lst), 5), squeeze=False)
for i, obs_noise in enumerate(obs_noise_lst):
    ax = axes[0, i]
    crit1 = crit1_scores_all[obs_noise][-1] # last trial
    crit2 = crit2_scores_all[obs_noise][-1]
    ax.scatter(crit1, crit2)
    ax.set_xlabel('Crit 1')
    ax.set_ylabel('Crit 2')
    ax.set_title(r'$\sigma^2 = {}$'.format(obs_noise))
    # Use precomputed correlations
    annotation = f"Pearson: {pearson_corrs[obs_noise][-1]:.2f}\nSpearman: {spearman_corrs[obs_noise][-1]:.2f}"
    ax.annotate(annotation, xy=(0.98, 0.98), xycoords='axes fraction', fontsize=10,
                ha='right', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))
plt.tight_layout()
fig.savefig(os.path.join(results_dir, 'scatter.png'))
# plt.show()

# --- Correlation vs Observation Noise (log scale) ---
# Compute means and SEM over trials for each noise
pearson_means = [pearson_corrs[noise].mean() for noise in obs_noise_lst]
spearman_means = [spearman_corrs[noise].mean() for noise in obs_noise_lst]
pearson_sems = [pearson_corrs[noise].std(ddof=1) / np.sqrt(len(pearson_corrs[noise])) for noise in obs_noise_lst]
spearman_sems = [spearman_corrs[noise].std(ddof=1) / np.sqrt(len(spearman_corrs[noise])) for noise in obs_noise_lst]

fig2, ax1 = plt.subplots(figsize=(7, 5))
ax1.set_xscale('log')
ax1.errorbar(obs_noise_lst, pearson_means, yerr=pearson_sems, marker='o', color='tab:blue', label='Pearson', capsize=4)
ax1.set_xlabel(r'Observation noise $\sigma^2$ (log scale)')
ax1.set_ylabel('Pearson correlation', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')

ax2 = ax1.twinx()
ax2.errorbar(obs_noise_lst, spearman_means, yerr=spearman_sems, marker='s', color='tab:red', label='Spearman', capsize=4)
ax2.set_ylabel('Spearman correlation', color='tab:red')
ax2.tick_params(axis='y', labelcolor='tab:red')

# Combine legends from both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right')

ax1.set_title('Correlation between Crit 1 and Crit 2')
# Add annotation for group construction method in the top-left, no box, dark grey, monospace font
annotation_text = (
    f"group construction: {subset_construction_method}\n"
    f"test point: " + ("outlier" if test_point_outlier else "random")
)
ax1.annotate(annotation_text,
             xy=(0.02, 0.98), xycoords='axes fraction', fontsize=11,
             ha='left', va='top', color='#333333', fontfamily='monospace')
fig2.tight_layout()
fig2.savefig(os.path.join(results_dir, 'correlation_vs_noise.png'))
# plt.show()

# Save config settings to a simple text file
with open(os.path.join(results_dir, 'config.txt'), 'w') as f:
    f.write('obs_noise_lst: ' + str(obs_noise_lst) + '\n')
    f.write('subset_construction_method: ' + str(subset_construction_method) + '\n')
    f.write('test_point_outlier: ' + str(test_point_outlier) + '\n')
    f.write('n_samples: ' + str(n_samples) + '\n')
    f.write('n_features: ' + str(n_features) + '\n')
    f.write('kernel_type: ' + str(kernel_type) + '\n')
    if kernel_type == 'rbf':
        f.write('rbf_lengthscale: ' + str(rbf_lengthscale) + '\n')
        f.write('rbf_variance: ' + str(rbf_variance) + '\n')
    f.write('subset_size_lower_prop: ' + str(subset_size_lower_prop) + '\n')
    f.write('subset_size_upper_prop: ' + str(subset_size_upper_prop) + '\n')
    f.write('n_subsets: ' + str(n_subsets) + '\n')
    f.write('n_trials: ' + str(n_trials) + '\n')

# TODO: idea to put annotation of kernel type