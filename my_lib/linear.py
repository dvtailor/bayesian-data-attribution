import torch

JITTER = 1e-6


def calculate_entropy(cov_matrix: torch.Tensor) -> torch.Tensor:
    """
    Differential entropy of a Gaussian given its covariance matrix.

    • Scalar (shape []): H = ½ log(2 π e σ²)
    • Univariate   (d = 1): H = ½ log(2 π e σ²)
    • Multivariate (d > 1): H = ½ [ d log(2 π e) + log det Σ ]
    """
    # Handle scalar case (0-dimensional tensor)
    if cov_matrix.dim() == 0:
        variance = cov_matrix
        if variance <= 0:
            raise ValueError(f"Variance must be positive, got {variance}.")
        return 0.5 * torch.log(2 * torch.pi * torch.e * variance)

    # Assert that non-scalar tensors are 2-dimensional matrices
    assert cov_matrix.dim() == 2, f"Expected 2D covariance matrix or scalar, got {cov_matrix.dim()}D tensor"

    d = cov_matrix.shape[0]

    # add jitter for numerical stability on the original device / dtype
    cov_matrix_stable = cov_matrix + torch.eye(d, dtype=cov_matrix.dtype,
                                               device=cov_matrix.device) * JITTER

    sign, logdet = torch.linalg.slogdet(cov_matrix_stable)
    if sign <= 0:
        raise ValueError("Covariance matrix is not positive-definite.")

    # Convert the constant to a tensor with the same device and dtype as the covariance matrix
    log_constant = torch.tensor(2 * torch.pi * torch.e, dtype=cov_matrix.dtype, device=cov_matrix.device)
    return 0.5 * (d * torch.log(log_constant) + logdet)


def compute_predictive_variance_ws(features_train, test_feature, obs_noise, return_cholesky=False):
    """
    Compute the predictive variance at a test point using linear kernel (weight-space formulation).
    
    Args:
        features_train: torch.Tensor of shape (N, D) - training data, or None for prior only
        test_feature: torch.Tensor of shape (D,) - test point
        obs_noise: observation noise variance
        return_cholesky: whether to return the Cholesky factor of the covariance matrix

    Returns:
        predictive variance : torch.Tensor of shape (1,)
        Cholesky factor : torch.Tensor of shape (D, D) (if return_cholesky=True)
    """
    # Handle the case where x_train is None (prior only)
    if features_train is None:
        # Precision matrix is just identity, so S_N = I
        # a = S_N^{-1} * x_test = I^{-1} * x_test = x_test
        # result = x_test @ a = x_test @ x_test = ||x_test||^2
        result = torch.norm(test_feature)**2
        if return_cholesky:
            # Identity matrix for Cholesky factor
            L = torch.eye(len(test_feature), dtype=test_feature.dtype, device=test_feature.device)
            return result, L
        else:
            return result

    n_features = features_train.shape[1]

    # NB: better to do block matrix multiplication with some CUDA_MAX_DIM_SIZE (similar to trak.score_computers.BasicScoreComputer)
    # but this is set to 20k anyway (close to highest setting that will consider)
    # 2. Form S_N efficiently:  S_N = I_d + x_train_scaledᵀ x_train_scaled
    #    Compute the matrix multiplication directly
    S = (1./obs_noise) * torch.mm(features_train.T, features_train)
    # Add identity matrix to diagonal elements in-place to save memory
    S.diagonal().add_(1.0)

    # 3. Cholesky factorisation
    L, _ = torch.linalg.cholesky_ex(S, upper=False, check_errors=True)

    # a  = S_N^{-1} x_*   (d-vector)
    a = torch.cholesky_solve(test_feature.unsqueeze(-1), L, upper=False).squeeze(-1)

    if return_cholesky:
        return torch.dot(test_feature, a), L
    else:
        return torch.dot(test_feature, a)


def tda_mi_obj1_ws(x_train, x_test, indices_train_subset, obs_noise):
    '''
    Weight-space implementation of linear kernel; use when D << N
    Args:
        x_train: torch.Tensor of shape (N, D)
        x_test: torch.Tensor of shape (D,)
        indices_train_subset: list of indices of length M
        obs_noise: observation noise variance
    '''
    f_test_prior_var = torch.norm(x_test)**2
    
    x_train_subset = x_train[indices_train_subset]
    f_test_post_var = compute_predictive_variance_ws(x_train_subset, x_test, obs_noise)

    f_test_prior_entropy = calculate_entropy(f_test_prior_var)
    f_test_post_entropy = calculate_entropy(f_test_post_var)

    return -f_test_post_entropy + f_test_prior_entropy


def tda_mi_obj2_ws(x_train, x_test, indices_train_subset, obs_noise):
    '''
    Weight-space implementation of linear kernel; use when D << N
    Not most efficient implementation since does two "solves" whereas possible to re-use the first solve on full data
    Args:
        x_train: torch.Tensor of shape (N, D)
        x_test: torch.Tensor of shape (D,)
        indices_train_subset: list of indices of length M
        obs_noise: observation noise variance
    '''
    f_test_post_all_var = compute_predictive_variance_ws(x_train, x_test, obs_noise)
    f_test_post_all_entropy = calculate_entropy(f_test_post_all_var)

    if len(indices_train_subset) == len(x_train):
        # If all points are in the subset, then the "rest" is just the prior
        f_test_post_cov_rest = torch.norm(x_test)**2
    else:
        all_indices = torch.arange(x_train.shape[0], dtype=torch.long, device=x_train.device)
        mask = ~torch.isin(all_indices, torch.tensor(indices_train_subset, dtype=torch.long, device=x_train.device))
        indices_train_rest = all_indices[mask]
        x_train_rest = x_train[indices_train_rest]
        f_test_post_cov_rest = compute_predictive_variance_ws(x_train_rest, x_test, obs_noise)
    f_test_post_entropy_rest = calculate_entropy(f_test_post_cov_rest)
        
    return -f_test_post_all_entropy + f_test_post_entropy_rest


def greedy_optimize_obj1_ws(features_train, test_feature, subset_size, obs_noise, var_approx=False, indices_subset=None):
    '''
    This does greedy optimization of Criteria 1:
        argmax{Crit_1} = argmin{Var(f_test | x_train_subset U {x_i})}
    The conditioning on the additional train point is efficiently implemented using Sherman-Morrison formula.
    If var_approx=True, then the linear-response variance correction is used.
    If indices_subset is provided, selection is restricted to those indices only.
    '''
    greedy_subset_indices = []

    for k in range(1, subset_size+1):
        if k == 1:
            x_train_subset = None
            remaining_indices = torch.arange(features_train.shape[0], device=features_train.device)
        else:
            x_train_subset = features_train[greedy_subset_indices]
            remaining_indices = torch.tensor([i for i in range(features_train.shape[0]) if i not in greedy_subset_indices], 
                                           device=features_train.device, dtype=torch.long)

        f_test_var, L = compute_predictive_variance_ws(x_train_subset, test_feature, obs_noise, return_cholesky=True)

        # Solve for all train points: A = S^{-1} @ x_train.T
        A = torch.cholesky_solve(features_train[remaining_indices].T, L, upper=False)
        f_train_rest_var = torch.einsum('ij,ji->i', features_train[remaining_indices], A)
        f_train_rest_test_cov = torch.einsum('i,ij->j', test_feature, A)

        # expression for AOI predictive variance from single Cholesky solve
        if var_approx:
            f_test_var_aoi = f_test_var - f_train_rest_test_cov**2 / obs_noise
        else:
            f_test_var_aoi = f_test_var - f_train_rest_test_cov**2 / (f_train_rest_var + obs_noise)

        # Find index of train point that minimises f_test_var_aoi
        if indices_subset is not None:
            # Restrict selection to indices that are in both remaining_indices and indices_subset
            indices_subset_tensor = torch.tensor(indices_subset, dtype=torch.long, device=features_train.device)
            # Find which positions in remaining_indices correspond to indices in indices_subset
            mask = torch.isin(remaining_indices, indices_subset_tensor)
            if not mask.any():
                raise ValueError(f"No valid indices found in intersection of remaining_indices and indices_subset at iteration {k}")
            # Only consider positions where mask is True
            valid_objectives = f_test_var_aoi[mask]
            min_idx_in_valid = torch.argmin(valid_objectives)
            # Get the position in remaining_indices
            valid_positions = torch.where(mask)[0]
            min_idx_in_rest = valid_positions[min_idx_in_valid]
        else:
            min_idx_in_rest = torch.argmin(f_test_var_aoi)
        # Map back to original x_train index space
        min_idx_in_original = remaining_indices[min_idx_in_rest]
        greedy_subset_indices.append(min_idx_in_original.item())

    return greedy_subset_indices


def greedy_optimize_obj2_ws(features_train, test_feature, subset_size, obs_noise, indices_subset=None):
    '''
    This does greedy optimization of Criteria 2:
        argmax{Crit_2} = argmax{Var(f_test | x_train_rest \ {x_i})}
    The downdate by the removed train point is efficiently implemented using Sherman-Morrison formula.
    If indices_subset is provided, selection is restricted to those indices only.
    '''
    greedy_subset_indices = []

    for k in range(1, subset_size+1):
        if k == 1:
            remaining_indices = torch.arange(features_train.shape[0], device=features_train.device)
        else:
            remaining_indices = torch.tensor([i for i in range(features_train.shape[0]) if i not in greedy_subset_indices], 
                                           device=features_train.device, dtype=torch.long)
            
        f_test_var, L = compute_predictive_variance_ws(features_train[remaining_indices], test_feature, obs_noise, return_cholesky=True)

        A = torch.cholesky_solve(features_train[remaining_indices].T, L, upper=False)
        f_i_var = torch.einsum('ij,ji->i', features_train[remaining_indices], A)
        f_i_test_cov = torch.einsum('i,ij->j', test_feature, A)

        f_test_var_loo = f_test_var + f_i_test_cov**2 / (obs_noise - f_i_var)

        # Find index of train point that maximises f_test_var_loo
        if indices_subset is not None:
            # Restrict selection to indices that are in both remaining_indices and indices_subset
            indices_subset_tensor = torch.tensor(indices_subset, dtype=torch.long, device=features_train.device)
            # Find which positions in remaining_indices correspond to indices in indices_subset
            mask = torch.isin(remaining_indices, indices_subset_tensor)
            if not mask.any():
                raise ValueError(f"No valid indices found in intersection of remaining_indices and indices_subset at iteration {k}")
            # Only consider positions where mask is True
            valid_objectives = f_test_var_loo[mask]
            max_idx_in_valid = torch.argmax(valid_objectives)
            # Get the position in remaining_indices
            valid_positions = torch.where(mask)[0]
            max_idx_in_rest = valid_positions[max_idx_in_valid]
        else:
            max_idx_in_rest = torch.argmax(f_test_var_loo)
        # Map back to original x_train index space
        max_idx_in_original = remaining_indices[max_idx_in_rest]
        greedy_subset_indices.append(max_idx_in_original.item())

    return greedy_subset_indices


def greedy_optimize_obj1_ws_multiquery(features_train, test_features, subset_size, obs_noise, var_approx=False):
    '''
    Multi-query version of greedy optimization of Criteria 1:
        argmax{Crit_1} = argmin{sum over queries of Var(f_test_i | x_train_subset U {x_j})}
    
    The conditioning on the additional train point is efficiently implemented using Sherman-Morrison formula.
    The objective is summed over all query points.
    
    NOTE: Computational cost scales with n_query. The key matrix multiply produces a 
    (n_query, n_remaining) matrix each iteration. 
    
    Args:
        features_train: torch.Tensor of shape (N, D) - training data
        test_features: torch.Tensor of shape (n_query, D) - multiple test/query points
        subset_size: number of points to select
        obs_noise: observation noise variance
        var_approx: if True, use linear-response variance correction
    
    Returns:
        list of selected indices
    '''
    greedy_subset_indices = []
    n_query = test_features.shape[0]
    
    # Use first test feature just to get the Cholesky factor (shape is the same for all)
    reference_test_feature = test_features[0]

    for k in range(1, subset_size+1):
        if k == 1:
            x_train_subset = None
            remaining_indices = torch.arange(features_train.shape[0], device=features_train.device)
        else:
            x_train_subset = features_train[greedy_subset_indices]
            remaining_indices = torch.tensor([i for i in range(features_train.shape[0]) if i not in greedy_subset_indices], 
                                           device=features_train.device, dtype=torch.long)

        # Get the Cholesky factor (we don't need f_test_var since it's constant and doesn't affect argmin)
        _, L = compute_predictive_variance_ws(x_train_subset, reference_test_feature, obs_noise, return_cholesky=True)

        # Solve for all remaining train points: A = S^{-1} @ x_train[remaining].T
        # A has shape (D, n_remaining)
        A = torch.cholesky_solve(features_train[remaining_indices].T, L, upper=False)
        
        # f_train_rest_var has shape (n_remaining,)
        f_train_rest_var = torch.einsum('ij,ji->i', features_train[remaining_indices], A)
        
        # f_train_rest_test_cov now has shape (n_query, n_remaining)
        # test_features: (n_query, D), A: (D, n_remaining) -> (n_query, n_remaining)
        f_train_rest_test_cov = torch.mm(test_features, A)

        # Compute objective: sum over queries of the variance reduction
        # We don't need f_test_var since it's constant across all remaining points
        # f_train_rest_test_cov**2 has shape (n_query, n_remaining)
        if var_approx:
            # Sum of squared covariances / obs_noise
            f_test_var_aoi_sum = -torch.sum(f_train_rest_test_cov**2, dim=0) / obs_noise
        else:
            # Sum of squared covariances / (f_train_rest_var + obs_noise)
            f_test_var_aoi_sum = -torch.sum(f_train_rest_test_cov**2, dim=0) / (f_train_rest_var + obs_noise)

        # Find index of train point that minimises the summed objective
        min_idx_in_rest = torch.argmin(f_test_var_aoi_sum)
        # Map back to original x_train index space
        min_idx_in_original = remaining_indices[min_idx_in_rest]
        greedy_subset_indices.append(min_idx_in_original.item())

    return greedy_subset_indices


def greedy_optimize_obj2_ws_multiquery(features_train, test_features, subset_size, obs_noise):
    '''
    Multi-query version of greedy optimization of Criteria 2:
        argmax{Crit_2} = argmax{sum over queries of Var(f_test_i | x_train_rest \ {x_j})}
    
    The downdate by the removed train point is efficiently implemented using Sherman-Morrison formula.
    The objective is summed over all query points.
    
    NOTE: Computational cost scales with n_query. The key matrix multiply produces a 
    (n_query, n_remaining) matrix each iteration. 
    
    Args:
        features_train: torch.Tensor of shape (N, D) - training data
        test_features: torch.Tensor of shape (n_query, D) - multiple test/query points
        subset_size: number of points to select
        obs_noise: observation noise variance
    
    Returns:
        list of selected indices
    '''
    greedy_subset_indices = []
    n_query = test_features.shape[0]
    
    # Use first test feature just to get the Cholesky factor (shape is the same for all)
    reference_test_feature = test_features[0]

    for k in range(1, subset_size+1):
        if k == 1:
            remaining_indices = torch.arange(features_train.shape[0], device=features_train.device)
        else:
            remaining_indices = torch.tensor([i for i in range(features_train.shape[0]) if i not in greedy_subset_indices], 
                                           device=features_train.device, dtype=torch.long)
        
        # Get the Cholesky factor (we don't need f_test_var since it's constant and doesn't affect argmax)
        _, L = compute_predictive_variance_ws(features_train[remaining_indices], reference_test_feature, obs_noise, return_cholesky=True)

        # Solve for all remaining train points: A = S^{-1} @ x_train[remaining].T
        # A has shape (D, n_remaining)
        A = torch.cholesky_solve(features_train[remaining_indices].T, L, upper=False)
        
        # f_i_var has shape (n_remaining,)
        f_i_var = torch.einsum('ij,ji->i', features_train[remaining_indices], A)
        
        # f_i_test_cov now has shape (n_query, n_remaining)
        # test_features: (n_query, D), A: (D, n_remaining) -> (n_query, n_remaining)
        f_i_test_cov = torch.mm(test_features, A)

        # Compute objective: sum over queries of the variance increase from LOO
        # We don't need f_test_var since it's constant across all remaining points
        # f_i_test_cov**2 has shape (n_query, n_remaining)
        # Sum the squared covariances over the query dimension first, then divide
        f_test_var_loo_sum = torch.sum(f_i_test_cov**2, dim=0) / (obs_noise - f_i_var)

        # Find index of train point that maximises the summed objective
        max_idx_in_rest = torch.argmax(f_test_var_loo_sum)
        # Map back to original x_train index space
        max_idx_in_original = remaining_indices[max_idx_in_rest]
        greedy_subset_indices.append(max_idx_in_original.item())

    return greedy_subset_indices
