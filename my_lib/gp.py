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

    # ----- Multivariate -----
    # add jitter for numerical stability on the original device / dtype
    cov_matrix_stable = cov_matrix + torch.eye(d, dtype=cov_matrix.dtype,
                                               device=cov_matrix.device) * JITTER

    sign, logdet = torch.linalg.slogdet(cov_matrix_stable)
    if sign <= 0:
        raise ValueError("Covariance matrix is not positive-definite.")

    # Convert the constant to a tensor with the same device and dtype as the covariance matrix
    log_constant = torch.tensor(2 * torch.pi * torch.e, dtype=cov_matrix.dtype, device=cov_matrix.device)
    return 0.5 * (d * torch.log(log_constant) + logdet)


def compute_predictive_variance(K_nn, K_n_star, K_star_star, obs_noise, K_nn_ridge_chol=None):
    '''
    Args:
        K_nn: torch.Tensor of shape (N, N) - train-train kernel matrix
        K_n_star: torch.Tensor of shape (N,) - train-test kernel vector
        K_star_star: torch.Tensor of shape (1,) - kernel evaluated at test point
        obs_noise: observation noise variance
        K_nn_ridge_chol: torch.Tensor of shape (N, N) - train-train kernel matrix Cholesky decomposition
    Returns:
        predictive variance : float
    '''
    if K_nn_ridge_chol is None:
        K_nn_ridge = K_nn + obs_noise * torch.eye(K_nn.shape[0], dtype=K_nn.dtype, device=K_nn.device)
        K_nn_ridge_chol, _ = torch.linalg.cholesky_ex(K_nn_ridge, upper=False, check_errors=True)
    a = torch.cholesky_solve(K_n_star.unsqueeze(-1), K_nn_ridge_chol, upper=False).squeeze(-1)
    return K_star_star - torch.dot(K_n_star, a)


def compute_leavemout_predictive_variance(f_star_all_var, K_nn_ridge_chol, K_n_star, indices_train_subset):
    '''
    Exploits partitioned matrix inversion lemma to relate predictive variance on full data 
    to predictive variance on leave-M-out data.
    This is a generalization of the leave-one-out expression commonly used for CV in GPR.
    Args:
        f_star_all_var: float - predictive variance of test point on all training data
        K_nn_ridge_chol: torch.Tensor of shape (N, N) - train-train kernel matrix Cholesky decomposition
        K_n_star: torch.Tensor of shape (N,) - train-test kernel vector
        indices_train_subset: list of indices of length M
    Returns:
        predictive variance : float
    '''
    RHS = torch.cat((K_n_star.unsqueeze(1),
                     torch.eye(K_nn_ridge_chol.size(0), device=K_nn_ridge_chol.device)[:, indices_train_subset]), 1)
    SOL = torch.cholesky_solve(RHS, K_nn_ridge_chol, upper=False)
    a, W = SOL[:, 0], SOL[:, 1:]
    a_S = a[indices_train_subset]
    C = W[indices_train_subset]
    Lc, _  = torch.linalg.cholesky_ex(C, upper=False, check_errors=True)
    z = torch.cholesky_solve(a_S.unsqueeze(-1), Lc).squeeze(-1)
    return f_star_all_var + torch.dot(z, a_S)


def tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, indices_train_subset, obs_noise):
    '''
    Args:
        K_tr_tr: torch.Tensor of shape (N, N) - train-train kernel matrix
        K_tr_te: torch.Tensor of shape (N, M) - train-test kernel matrix
        K_te_diag: torch.Tensor of shape (M,) - test-test kernel matrix diagonal
        test_idx: index of the test point
        indices_train_subset: list of indices of length K
        obs_noise: variance of Gaussian noise model
    Returns:
        mutual information : float
    '''
    f_test_prior_var = K_te_diag[test_idx]

    K_tr_tr_subset = K_tr_tr[indices_train_subset][:, indices_train_subset]
    K_tr_te_subset = K_tr_te[indices_train_subset][:, test_idx]

    f_test_post_var = compute_predictive_variance(K_tr_tr_subset, K_tr_te_subset, K_te_diag[test_idx], obs_noise)

    f_test_prior_entropy = calculate_entropy(f_test_prior_var)
    f_test_post_entropy = calculate_entropy(f_test_post_var)
    
    return -f_test_post_entropy + f_test_prior_entropy


def tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, indices_train_subset, obs_noise):
    '''
    Args:
        K_tr_tr: torch.Tensor of shape (N, N) - train-train kernel matrix
        K_tr_te: torch.Tensor of shape (N, M) - train-test kernel matrix
        K_te_diag: torch.Tensor of shape (M,) - test-test kernel matrix diagonal
        test_idx: index of the test point
        indices_train_subset: list of indices of length K
        obs_noise: variance of Gaussian noise model
    Returns:
        mutual information : float
    '''
    # K_tr_tr_ridge = K_tr_tr + obs_noise * torch.eye(K_tr_tr.shape[0], dtype=K_tr_tr.dtype, device=K_tr_tr.device)
    # K_tr_tr_ridge_chol, _ = torch.linalg.cholesky_ex(K_tr_tr_ridge, upper=False, check_errors=True)

    K_star_star = K_te_diag[test_idx]
    K_n_star = K_tr_te[:, test_idx]
    f_test_post_all_var = compute_predictive_variance(K_tr_tr, K_n_star, K_star_star, obs_noise) # K_tr_tr_ridge_chol
    f_test_post_all_entropy = calculate_entropy(f_test_post_all_var)

    if len(indices_train_subset) == K_tr_tr.shape[0]:
        f_test_post_cov_rest = K_star_star
    else:
        selected_mask = torch.zeros(K_tr_tr.shape[0], dtype=torch.bool)
        selected_mask[indices_train_subset] = True
        remaining_indices = torch.arange(K_tr_tr.shape[0])[~selected_mask]    
        f_test_post_cov_rest = compute_predictive_variance(K_tr_tr[remaining_indices][:,remaining_indices], K_n_star[remaining_indices], K_star_star, obs_noise)
        # NB: alternatively can use formula for leave-M-out predictive variance in order to re-use Cholesky factor on full data
        # f_test_post_cov_rest = compute_leavemout_predictive_variance(f_test_post_all_var, K_tr_tr_ridge_chol, K_n_star, indices_train_subset)
    f_test_post_entropy_rest = calculate_entropy(f_test_post_cov_rest)

    return -f_test_post_all_entropy + f_test_post_entropy_rest


def greedy_optimize_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size, var_approx=False):
    '''
    Computes Cholesky factor from scratch at each step, for small subset sizes usually no gain from incremental Cholesky update.
    Args:
        K_tr_tr: torch.Tensor of shape (N, N) - train-train kernel matrix
        K_tr_te: torch.Tensor of shape (N, M) - train-test kernel matrix
        K_te_diag: torch.Tensor of shape (M,) - test-test kernel matrix diagonal
        test_idx: index of the test point
        obs_noise: variance of Gaussian noise model
        subset_size: size of the subset to select
        var_approx: whether to use variance approximation
    Returns:
        greedy_subset_indices: list of indices of length subset_size
    '''
    greedy_subset_indices = []

    K_star_star = K_te_diag[test_idx]
    K_n_star = K_tr_te[:, test_idx]

    n_train = K_tr_tr.shape[0]

    # L = None # Cholesky factor that we incrementally update
    for k in range(1, subset_size+1):
        if k == 1:
            remaining_indices = torch.arange(n_train)

            f_test_var = K_star_star # (1,)
            f_train_rest_var = torch.diag(K_tr_tr) # (N,)
            f_train_rest_test_cov = K_n_star # (N,)
        else:
            # Convert list to tensor for boolean indexing
            selected_mask = torch.zeros(n_train, dtype=torch.bool)
            selected_mask[greedy_subset_indices] = True
            remaining_indices = torch.arange(n_train)[~selected_mask]

            # Compute Cholesky factor
            K_active_ridge = K_tr_tr[greedy_subset_indices][:,greedy_subset_indices] + obs_noise * torch.eye(len(greedy_subset_indices), dtype=K_tr_tr.dtype, device=K_tr_tr.device)
            L, _ = torch.linalg.cholesky_ex(K_active_ridge, upper=False, check_errors=True)

            a = torch.cholesky_solve(K_n_star[greedy_subset_indices,None], L, upper=False).squeeze(1) # (K,)
            f_test_var = K_star_star - torch.dot(K_n_star[greedy_subset_indices], a) # (1,)
            A = torch.cholesky_solve(K_tr_tr[greedy_subset_indices][:,remaining_indices], L, upper=False) # (K,N-K)
            f_train_rest_var = K_tr_tr[remaining_indices,remaining_indices] - torch.einsum('ij,ij->j', K_tr_tr[greedy_subset_indices][:,remaining_indices], A) # (N-K,)
            f_train_rest_test_cov = K_n_star[remaining_indices] - torch.einsum('i,ij->j', K_n_star[greedy_subset_indices], A) # (N-K,)

        if var_approx:
            f_test_var_aoi = f_test_var - f_train_rest_test_cov**2 / obs_noise
        else:
            f_test_var_aoi = f_test_var - f_train_rest_test_cov**2 / (f_train_rest_var + obs_noise)

        min_idx_in_rest = torch.argmin(f_test_var_aoi)
        min_idx_in_original = remaining_indices[min_idx_in_rest]
        greedy_subset_indices.append(min_idx_in_original.item())

        # if k == 1:
        #     L = torch.sqrt(K_tr_tr[min_idx_in_original,min_idx_in_original] + obs_noise).reshape(1,1)
        # else:
        #     alpha = torch.linalg.solve_triangular(L, K_tr_tr[greedy_subset_indices[:-1]][:,min_idx_in_original,None], upper=False).squeeze()
        #     gamma = torch.sqrt(K_tr_tr[min_idx_in_original,min_idx_in_original] + obs_noise - (alpha**2).sum())
        #     L = torch.block_diag(L, gamma)
        #     L[-1,:-1] = alpha
    
    return greedy_subset_indices


def greedy_optimize_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size):
    '''
    Computes Cholesky factor O(N^3) at each step. Could reduce to O(N^2) by downdating the Cholesky factor but has numerical instability issues
    for small observation noise.
    Args:
        K_tr_tr: torch.Tensor of shape (N, N) - train-train kernel matrix
        K_tr_te: torch.Tensor of shape (N, M) - train-test kernel matrix
        K_te_diag: torch.Tensor of shape (M,) - test-test kernel matrix diagonal
        test_idx: index of the test point
        obs_noise: variance of Gaussian noise model
        subset_size: size of the subset to select
    Returns:
        greedy_subset_indices: list of indices of length subset_size
    '''
    greedy_subset_indices = [] # assume len(greedy_subset_indices) < n_train

    K_star_star = K_te_diag[test_idx]
    K_n_star = K_tr_te[:, test_idx]

    n_train = K_tr_tr.shape[0]

    for k in range(1, subset_size+1):
        if k == 1:
            remaining_indices = torch.arange(n_train)
        else:
            selected_mask = torch.zeros(n_train, dtype=torch.bool)
            selected_mask[greedy_subset_indices] = True
            remaining_indices = torch.arange(n_train)[~selected_mask]

        # Compute Cholesky factor
        K_remainder_ridge = K_tr_tr[remaining_indices][:,remaining_indices] + obs_noise * torch.eye(len(remaining_indices), dtype=K_tr_tr.dtype, device=K_tr_tr.device)
        L, _ = torch.linalg.cholesky_ex(K_remainder_ridge, upper=False, check_errors=True)

        a = torch.cholesky_solve(K_n_star[remaining_indices,None], L, upper=False).squeeze(1) # (N-K,)
        f_test_var = K_star_star - torch.dot(K_n_star[remaining_indices], a) # (1,)
        A = torch.cholesky_solve(K_tr_tr[remaining_indices][:,remaining_indices], L, upper=False) # (N-K,N-K)
        f_i_var = K_tr_tr[remaining_indices,remaining_indices] - torch.einsum('ij,ji->i', K_tr_tr[remaining_indices][:,remaining_indices], A) # (N-K,)
        f_i_test_cov = K_n_star[remaining_indices] - torch.einsum('i,ij->j', K_n_star[remaining_indices], A) # (N-K,)

        f_test_var_loo = f_test_var + f_i_test_cov**2 / (obs_noise - f_i_var)

        # Find index of train point that maximises f_test_var_loo
        max_idx_in_rest = torch.argmax(f_test_var_loo)
        # Map back to original x_train index space
        max_idx_in_original = remaining_indices[max_idx_in_rest]
        greedy_subset_indices.append(max_idx_in_original.item())

    return greedy_subset_indices
