import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV


def fit_logistic_regression_and_get_misclassified_indices(features, targets, features_test, targets_test, delta_n, rng=None):
    '''
    Fit a logistic regression model and return the misclassified indices.
    Assumes `features` and `features_test` include a bias term.
    Args:
        features: numpy array of shape (n_train, n_features)
        targets: numpy array of shape (n_train,)
        features_test: numpy array of shape (n_test, n_features)
        targets_test: numpy array of shape (n_test,)
        rng: random number generator
    Returns:
        misclassified_indices: list of length (n_misclassified,)
    '''
    if rng is None:
        rng = np.random.default_rng()

    # delta_n_lst = np.logspace(-6,-1,50) # delta/N
    # delta_grid = delta_n_lst*len(features)
    # logreg_args = {
    #     'penalty': 'l2',
    #     'Cs': 1.0 / delta_grid,
    #     'fit_intercept': False,
    #     'scoring': 'neg_log_loss',
    #     'random_state': rng.integers(0, 2**32),
    #     'n_jobs': 1, # control for parallelization
    #     'solver': 'lbfgs',
    #     'max_iter': 10000
    # }

    # n_folds = 5
    # cv = StratifiedKFold(n_folds, shuffle=True, random_state=rng.integers(0, 2**32))
    # sklearn_model = LogisticRegressionCV(cv=cv, **logreg_args)
    # sklearn_model.fit(features, targets.flatten())

    # delta_optimal = 1./sklearn_model.C_[0]
    # print("#### Logistic regression fit with CV on regularization ####")
    # print(f"Delta/N optimal: {delta_optimal/len(features)}")

    delta = delta_n*len(features)
    logreg_args = {
        'penalty': 'l2',
        'C': 1.0 / delta,
        'fit_intercept': False,
        'random_state': rng.integers(0, 2**32),
        'solver': 'lbfgs',
        'max_iter': 10000
    }
    sklearn_model = LogisticRegression(**logreg_args)
    sklearn_model.fit(features, targets.flatten())

    # Evaluate train and test accuracy
    preds = sklearn_model.predict(features)
    preds_test = sklearn_model.predict(features_test)

    train_accuracy = np.mean(preds == targets)
    test_accuracy = np.mean(preds_test == targets_test)
    print(f"Train accuracy: {train_accuracy:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Get indices of misclassified test points
    misclassified_indices = np.where(preds_test != targets_test)[0].tolist()
    print(f"Number of misclassified test points: {len(misclassified_indices)}")

    return misclassified_indices
