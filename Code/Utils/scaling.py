"""Scaling utilities for feature standardization."""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def fit_scaler(
    X: pd.DataFrame | np.ndarray,
    method: str = "standard",
) -> StandardScaler:
    """Fit a scaler on training data.

    Args:
        X: Training features.
        method: Scaling method ('standard' for z-score).

    Returns:
        Fitted scaler object.
    """
    if method != "standard":
        raise ValueError(f"Unknown scaling method: {method}")

    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


def transform_with_scaler(
    X: pd.DataFrame | np.ndarray,
    scaler: StandardScaler,
    feature_names: Optional[list[str]] = None,
) -> pd.DataFrame | np.ndarray:
    """Transform features using a fitted scaler.

    Args:
        X: Features to transform.
        scaler: Fitted scaler.
        feature_names: Column names if returning DataFrame.

    Returns:
        Transformed features (same type as input).
    """
    is_df = isinstance(X, pd.DataFrame)
    if is_df:
        index = X.index
        cols = X.columns if feature_names is None else feature_names
        X_arr = X.values
    else:
        X_arr = X

    X_scaled = scaler.transform(X_arr)

    if is_df:
        return pd.DataFrame(X_scaled, index=index, columns=cols)
    return X_scaled


def inverse_transform(
    X: pd.DataFrame | np.ndarray,
    scaler: StandardScaler,
    feature_names: Optional[list[str]] = None,
) -> pd.DataFrame | np.ndarray:
    """Inverse transform scaled features.

    Args:
        X: Scaled features.
        scaler: Fitted scaler used for original transform.
        feature_names: Column names if returning DataFrame.

    Returns:
        Original-scale features.
    """
    is_df = isinstance(X, pd.DataFrame)
    if is_df:
        index = X.index
        cols = X.columns if feature_names is None else feature_names
        X_arr = X.values
    else:
        X_arr = X

    X_inv = scaler.inverse_transform(X_arr)

    if is_df:
        return pd.DataFrame(X_inv, index=index, columns=cols)
    return X_inv


def fit_transform_train_test(
    X_train: pd.DataFrame | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    method: str = "standard",
) -> Tuple[pd.DataFrame | np.ndarray, pd.DataFrame | np.ndarray, StandardScaler]:
    """Fit scaler on train, transform both train and test.

    This is the standard pattern to avoid data leakage.

    Args:
        X_train: Training features.
        X_test: Test features.
        method: Scaling method.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, scaler).
    """
    scaler = fit_scaler(X_train, method=method)
    X_train_scaled = transform_with_scaler(X_train, scaler)
    X_test_scaled = transform_with_scaler(X_test, scaler)
    return X_train_scaled, X_test_scaled, scaler


def scale_target(
    y: pd.Series | np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Standardize a target variable.

    Args:
        y: Target values.

    Returns:
        Tuple of (scaled_y, mean, std).
    """
    y_arr = np.asarray(y).ravel()
    mean = np.nanmean(y_arr)
    std = np.nanstd(y_arr)
    if std == 0:
        std = 1.0  # Avoid division by zero
    y_scaled = (y_arr - mean) / std
    return y_scaled, mean, std


def unscale_target(
    y_scaled: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """Reverse target standardization.

    Args:
        y_scaled: Scaled target values.
        mean: Original mean.
        std: Original standard deviation.

    Returns:
        Original-scale target values.
    """
    return y_scaled * std + mean
