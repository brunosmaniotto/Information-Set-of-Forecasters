"""Factor Analysis using PCA with Bai-Ng Information Criterion.

Methods:
- Standard PCA decomposition
- Bai-Ng IC for factor selection (IC1, IC2, IC3)
- Varimax rotation for interpretability

References:
    Bai, J., & Ng, S. (2002). Determining the number of factors in approximate
    factor models. Econometrica, 70(1), 191-221.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg


@dataclass
class PCAResult:
    """Result of PCA factor analysis."""

    # Factor loadings (n_features, n_factors)
    loadings: np.ndarray

    # Factor scores (n_samples, n_factors)
    factors: np.ndarray

    # Explained variance ratio
    explained_variance_ratio: np.ndarray

    # Cumulative explained variance
    cumulative_variance: np.ndarray

    # Number of factors selected
    n_factors: int

    # Selection criterion used
    selection_method: str

    # Rotated loadings (if rotation applied)
    rotated_loadings: Optional[np.ndarray] = None

    # Feature names
    feature_names: Optional[List[str]] = None


def standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize data to zero mean and unit variance.

    Args:
        X: Data matrix (n_samples, n_features).

    Returns:
        Tuple of (standardized_X, means, stds).
    """
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=1)
    stds[stds < 1e-10] = 1.0  # Avoid division by zero

    X_std = (X - means) / stds
    return X_std, means, stds


def compute_pca(
    X: np.ndarray,
    n_components: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PCA decomposition.

    Args:
        X: Standardized data matrix (n_samples, n_features).
        n_components: Number of components (default: min(n_samples, n_features)).

    Returns:
        Tuple of (loadings, factors, eigenvalues, explained_variance_ratio).
    """
    n_samples, n_features = X.shape

    if n_components is None:
        n_components = min(n_samples, n_features)

    # Compute covariance matrix
    cov = np.cov(X, rowvar=False)

    # Eigendecomposition
    eigenvalues, eigenvectors = linalg.eigh(cov)

    # Sort by decreasing eigenvalue
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Keep top k components
    eigenvalues = eigenvalues[:n_components]
    loadings = eigenvectors[:, :n_components]

    # Compute factor scores
    factors = X @ loadings

    # Explained variance ratio
    total_var = np.sum(np.diag(cov))
    explained_variance_ratio = eigenvalues / total_var

    return loadings, factors, eigenvalues, explained_variance_ratio


def bai_ng_ic(
    X: np.ndarray,
    max_factors: int = 20,
    criterion: str = "IC2",
) -> Tuple[int, Dict[str, np.ndarray]]:
    """Select number of factors using Bai-Ng Information Criterion.

    IC1 = V(k) + k * ((N + T) / NT) * ln(NT / (N + T))
    IC2 = V(k) + k * ((N + T) / NT) * ln(min(N, T))
    IC3 = V(k) + k * (ln(min(N, T)) / min(N, T))

    where V(k) is the residual variance with k factors.

    Args:
        X: Standardized data matrix (n_samples, n_features).
        max_factors: Maximum factors to consider.
        criterion: Which IC to use ("IC1", "IC2", "IC3", or "all").

    Returns:
        Tuple of (optimal_k, ic_values_dict).
    """
    T, N = X.shape  # T = time periods, N = variables
    max_k = min(max_factors, min(T, N) - 1)

    # Compute eigenvalues
    cov = np.cov(X, rowvar=False)
    eigenvalues = linalg.eigvalsh(cov)[::-1]  # Descending order

    # Total variance
    total_var = np.sum(eigenvalues)

    # Compute IC for each k
    ic1_values = np.zeros(max_k + 1)
    ic2_values = np.zeros(max_k + 1)
    ic3_values = np.zeros(max_k + 1)

    for k in range(max_k + 1):
        # Residual variance (fraction unexplained)
        if k == 0:
            V_k = 1.0
        else:
            V_k = 1.0 - np.sum(eigenvalues[:k]) / total_var

        # Penalty terms
        C_NT = (N + T) / (N * T)
        penalty1 = C_NT * np.log((N * T) / (N + T))
        penalty2 = C_NT * np.log(min(N, T))
        penalty3 = np.log(min(N, T)) / min(N, T)

        ic1_values[k] = V_k + k * penalty1
        ic2_values[k] = V_k + k * penalty2
        ic3_values[k] = V_k + k * penalty3

    ic_dict = {
        "IC1": ic1_values,
        "IC2": ic2_values,
        "IC3": ic3_values,
    }

    # Select optimal k
    if criterion == "IC1":
        optimal_k = int(np.argmin(ic1_values))
    elif criterion == "IC2":
        optimal_k = int(np.argmin(ic2_values))
    elif criterion == "IC3":
        optimal_k = int(np.argmin(ic3_values))
    elif criterion == "all":
        # Use majority vote
        k1 = int(np.argmin(ic1_values))
        k2 = int(np.argmin(ic2_values))
        k3 = int(np.argmin(ic3_values))
        optimal_k = int(np.median([k1, k2, k3]))
    else:
        raise ValueError(f"Unknown criterion: {criterion}")

    # Ensure at least 1 factor
    optimal_k = max(1, optimal_k)

    return optimal_k, ic_dict


def varimax_rotation(
    loadings: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Varimax rotation to factor loadings.

    Maximizes the variance of squared loadings within each factor.

    Args:
        loadings: Factor loadings (n_features, n_factors).
        max_iter: Maximum iterations.
        tol: Convergence tolerance.

    Returns:
        Tuple of (rotated_loadings, rotation_matrix).
    """
    n_features, n_factors = loadings.shape

    if n_factors < 2:
        return loadings.copy(), np.eye(n_factors)

    # Initialize rotation matrix
    rotation = np.eye(n_factors)
    rotated = loadings.copy()

    for iteration in range(max_iter):
        old_rotated = rotated.copy()

        for i in range(n_factors - 1):
            for j in range(i + 1, n_factors):
                # Extract columns i and j (must copy to avoid view aliasing)
                x = rotated[:, i].copy()
                y = rotated[:, j].copy()

                # Compute rotation angle
                u = x ** 2 - y ** 2
                v = 2 * x * y

                A = np.sum(u)
                B = np.sum(v)
                C = np.sum(u ** 2 - v ** 2)
                D = 2 * np.sum(u * v)

                # Optimal angle
                num = D - 2 * A * B / n_features
                denom = C - (A ** 2 - B ** 2) / n_features

                if abs(denom) < 1e-10:
                    continue

                phi = 0.25 * np.arctan2(num, denom)

                # Apply rotation
                cos_phi = np.cos(phi)
                sin_phi = np.sin(phi)

                rotated[:, i] = cos_phi * x + sin_phi * y
                rotated[:, j] = -sin_phi * x + cos_phi * y

                # Update rotation matrix
                rot_ij = np.eye(n_factors)
                rot_ij[i, i] = cos_phi
                rot_ij[j, j] = cos_phi
                rot_ij[i, j] = sin_phi
                rot_ij[j, i] = -sin_phi
                rotation = rotation @ rot_ij

        # Check convergence
        change = np.max(np.abs(rotated - old_rotated))
        if change < tol:
            break

    return rotated, rotation


def factor_analysis(
    X: np.ndarray,
    n_factors: Optional[int] = None,
    selection_criterion: str = "IC2",
    max_factors: int = 20,
    apply_varimax: bool = True,
    feature_names: Optional[List[str]] = None,
) -> PCAResult:
    """Perform factor analysis with automatic factor selection.

    Args:
        X: Data matrix (n_samples, n_features).
        n_factors: Number of factors (if None, use Bai-Ng IC).
        selection_criterion: IC criterion for factor selection.
        max_factors: Maximum factors for Bai-Ng.
        apply_varimax: Whether to apply Varimax rotation.
        feature_names: Names of features.

    Returns:
        PCAResult with loadings, factors, and diagnostics.
    """
    # Standardize
    X_std, means, stds = standardize(X)
    n_samples, n_features = X_std.shape

    # Select number of factors
    if n_factors is None:
        n_factors, ic_values = bai_ng_ic(X_std, max_factors, selection_criterion)
        selection_method = f"bai_ng_{selection_criterion}"
    else:
        selection_method = "user_specified"

    # Compute PCA
    loadings, factors, eigenvalues, explained_variance_ratio = compute_pca(
        X_std, n_factors
    )

    # Cumulative variance
    cumulative_variance = np.cumsum(explained_variance_ratio)

    # Varimax rotation
    rotated_loadings = None
    if apply_varimax and n_factors > 1:
        rotated_loadings, _ = varimax_rotation(loadings)

    return PCAResult(
        loadings=loadings,
        factors=factors,
        explained_variance_ratio=explained_variance_ratio,
        cumulative_variance=cumulative_variance,
        n_factors=n_factors,
        selection_method=selection_method,
        rotated_loadings=rotated_loadings,
        feature_names=feature_names,
    )


def get_top_loadings(
    result: PCAResult,
    factor_idx: int = 0,
    top_k: int = 10,
    use_rotated: bool = True,
) -> List[Tuple[str, float]]:
    """Get top features by loading magnitude for a factor.

    Args:
        result: PCAResult.
        factor_idx: Which factor to analyze.
        top_k: Number of top features.
        use_rotated: Use rotated loadings if available.

    Returns:
        List of (feature_name, loading) tuples.
    """
    if use_rotated and result.rotated_loadings is not None:
        loadings = result.rotated_loadings
    else:
        loadings = result.loadings

    if factor_idx >= loadings.shape[1]:
        return []

    factor_loadings = loadings[:, factor_idx]
    top_idx = np.argsort(np.abs(factor_loadings))[::-1][:top_k]

    names = result.feature_names or [f"var_{i}" for i in range(len(factor_loadings))]

    return [(names[i], float(factor_loadings[i])) for i in top_idx]


def pca_summary(result: PCAResult) -> Dict:
    """Convert PCA result to summary dictionary.

    Args:
        result: PCAResult.

    Returns:
        Summary dictionary for JSON serialization.
    """
    summary = {
        "method": "pca_factor_analysis",
        "n_factors": result.n_factors,
        "selection_method": result.selection_method,
        "explained_variance_ratio": result.explained_variance_ratio.tolist(),
        "cumulative_variance": result.cumulative_variance.tolist(),
        "total_variance_explained": float(result.cumulative_variance[-1]),
    }

    # Top loadings per factor
    for i in range(result.n_factors):
        top = get_top_loadings(result, i, top_k=5)
        summary[f"factor_{i + 1}_top_loadings"] = [
            {"feature": name, "loading": load} for name, load in top
        ]

    return summary
