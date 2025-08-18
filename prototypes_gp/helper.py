import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

JITTER = 1e-6


def calculate_entropy(cov_matrix):
    """
    Calculate the entropy of a Gaussian distribution given its covariance matrix.
    
    For univariate (1x1): H = (1/2) * log(2πeσ²)
    For multivariate: H = (1/2) * (d * log(2πe) + log(det(Σ)))
    where d is the dimensionality and Σ is the covariance matrix
    """
    d = cov_matrix.shape[0]  # number of test points
    
    # Special case for univariate Gaussian (1x1 matrix)
    if d == 1:
        variance = cov_matrix[0, 0]
        if variance <= 0:
            print(f"Warning: Variance is not positive (variance={variance})")
            return np.nan
        # Univariate Gaussian entropy: H = (1/2) * log(2πeσ²)
        entropy = 0.5 * np.log(2 * np.pi * np.e * variance)
        return entropy
    
    # Multivariate case
    # Add small jitter to diagonal for numerical stability
    cov_matrix_stable = cov_matrix + np.eye(d) * JITTER
    
    # Calculate log determinant safely
    sign, logdet = np.linalg.slogdet(cov_matrix_stable)
    if sign <= 0:
        print(f"Warning: Covariance matrix is not positive definite (sign={sign})")
        return np.nan
    
    # Entropy formula for multivariate Gaussian
    entropy = 0.5 * (d * np.log(2 * np.pi * np.e) + logdet)
    
    return entropy


def tda_mi_obj1(x_train, x_test, indices_train_subset, obs_noise=0., kernel=None):
    if kernel is None:
        kernel = RBF(1.0, "fixed")
    f_test_prior_cov = kernel(x_test, x_test)

    gp = GaussianProcessRegressor(kernel=kernel, alpha=obs_noise+JITTER)
    x_train_subset = x_train[indices_train_subset]
    y_train_subset = np.ones(x_train_subset.shape[0]) # dummy targets just to work with gp.fit()
    gp.fit(x_train_subset, y_train_subset)
    _, f_test_post_cov = gp.predict(x_test, return_cov=True)

    f_test_prior_entropy = calculate_entropy(f_test_prior_cov)
    f_test_post_entropy = calculate_entropy(f_test_post_cov)

    return {
        'score': -f_test_post_entropy + f_test_prior_entropy,
        'prior_entropy': f_test_prior_entropy,
        'post_entropy': f_test_post_entropy
    }


def tda_mi_obj2(x_train, x_test, indices_train_subset, obs_noise=0., kernel=None):
    if kernel is None:
        kernel = RBF(1.0, "fixed")
    
    gp = GaussianProcessRegressor(kernel=kernel, alpha=obs_noise+JITTER)
    y_train = np.ones(x_train.shape[0]) # dummy targets
    gp.fit(x_train, y_train)
    _, f_test_post_all_cov = gp.predict(x_test, return_cov=True)
    f_test_post_all_entropy = calculate_entropy(f_test_post_all_cov)
    
    # If all points are in the subset, then we just have the prior
    if len(indices_train_subset) == len(x_train):
        f_test_post_cov_rest = kernel(x_test, x_test)
    else:
        gp = GaussianProcessRegressor(kernel=kernel, alpha=obs_noise+JITTER)
        indices_train_rest = np.setdiff1d(np.arange(x_train.shape[0]), indices_train_subset)
        x_train_rest = x_train[indices_train_rest]
        y_train_rest = np.ones(x_train_rest.shape[0])
        gp.fit(x_train_rest, y_train_rest)
        
        _, f_test_post_cov_rest = gp.predict(x_test, return_cov=True)
    f_test_post_entropy_rest = calculate_entropy(f_test_post_cov_rest)

    return {
        'score': -f_test_post_all_entropy + f_test_post_entropy_rest,
        'post_all_entropy': f_test_post_all_entropy,
        'post_rest_entropy': f_test_post_entropy_rest
    } 


def tda_mi_obj2_cross_influence(x_train, x_test, obs_noise=0., kernel=None):
    """
    Compute the cross-influence score for each point in the training set based on Crit 2
    Assume x_test is a single point
    Uses partitioned matrix inversion trick to re-use Gram inversion on full fit
    """
    if kernel is None:
        kernel = RBF(1.0, "fixed")
    
    gp = GaussianProcessRegressor(kernel=kernel, alpha=obs_noise+JITTER)
    y_train = np.ones(x_train.shape[0]) # dummy targets
    gp.fit(x_train, y_train)
    _, f_test_post_var = gp.predict(x_test, return_cov=True)
    h_test = (1./gp.alpha) * f_test_post_var.squeeze()
    
    cross_influence_scores = []
    for ii in range(x_train.shape[0]):
        x_i_test = np.vstack((x_train[None,ii],x_test)) # (2,n_features)
        _, f_i_test_post_cov_mtx = gp.predict(x_i_test, return_cov=True)

        h_i = (1./gp.alpha) * f_i_test_post_cov_mtx[0,0]
        h_i_test = (1./gp.alpha) * f_i_test_post_cov_mtx[0,1]

        score = np.log(1 + h_i_test**2 / (h_test * (1 - h_i)))/2
        cross_influence_scores.append(score)

    return np.array(cross_influence_scores) 