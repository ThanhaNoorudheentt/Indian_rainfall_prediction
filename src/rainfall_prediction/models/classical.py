"""Classical and kernel-based regression models (KNN, RBFNet, SVR)."""

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


class KNN(KNeighborsRegressor):
    """K-Nearest Neighbors regressor wrapper with keyword-only metric."""

    def __init__(
        self,
        n_neighbors: int | np.signedinteger = 5,
        *,
        metric: str | Callable[..., Any] = "euclidean",
    ) -> None:
        super().__init__(n_neighbors=n_neighbors, metric=metric)


class RBFNet(RegressorMixin, BaseEstimator):
    """Radial-Basis-Function network with k-means centers and ridge least squares.

    ``y_hat = b + sum_i w_i * exp(-||x - c_i||^2 / (2 * sigma^2))``.

    Parameters
    ----------
    n_centers : int, optional
        Number of hidden RBF units (k-means clusters), by default 15.
    sigma_scale : float, optional
        Multiplier on Haykin's width ``sigma = d_max / sqrt(2 * n_centers)``, by default 1.0.
    alpha : float, optional
        Ridge regularization penalty for output weights, by default 1e-3.
    seed : int | None, optional
        Random seed for k-means clustering, by default None.
    """

    def __init__(
        self,
        n_centers: int = 15,
        sigma_scale: float = 1.0,
        alpha: float = 1e-3,
        seed: int | None = None,
    ) -> None:
        self.n_centers = n_centers
        self.sigma_scale = sigma_scale
        self.alpha = alpha
        self.seed = seed

    def _design(self, X: np.ndarray) -> np.ndarray:
        d2 = cdist(X, self.centers_, "sqeuclidean")
        H = np.exp(-d2 / (2 * self.sigma_**2))
        return np.hstack([H, np.ones((len(X), 1))])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RBFNet":
        """Fit k-means centers and ridge-regularized output weights."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        k = min(self.n_centers, len(X))

        km = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(X)
        self.centers_ = km.cluster_centers_

        d_max = cdist(self.centers_, self.centers_).max()
        self.sigma_ = max(self.sigma_scale * d_max / np.sqrt(2 * k), 1e-8)

        self.y_mean_ = float(y.mean())
        self.y_std_ = max(float(y.std()), 1e-8)
        t = (y - self.y_mean_) / self.y_std_

        H = self._design(X)
        A = H.T @ H + self.alpha * np.eye(H.shape[1])
        self.coef_ = np.linalg.solve(A, H.T @ t)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for ``X``."""
        H = self._design(np.asarray(X, dtype=float))
        return (H @ self.coef_) * self.y_std_ + self.y_mean_


def make_svr(
    C: float = 10.0,
    epsilon: float = 0.1,
    gamma: str | float = "scale",
    kernel: str = "rbf",
) -> TransformedTargetRegressor:
    """Create an epsilon-SVR with standardized targets.

    Parameters
    ----------
    C : float, optional
        Regularization parameter, by default 10.0.
    epsilon : float, optional
        Epsilon-tube width in units of target standard deviation, by default 0.1.
    gamma : str | float, optional
        Kernel coefficient, by default "scale".
    kernel : str, optional
        Kernel type, by default "rbf".
    """
    return TransformedTargetRegressor(
        regressor=SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma),
        transformer=StandardScaler(),
    )

