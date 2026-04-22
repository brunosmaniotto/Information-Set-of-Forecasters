"""Bootstrap utilities for block-preserving resampling and HAC variance.

Shared between mcs.py and spa.py. The DM/GW modules use their own HAC
inline (with different lag conventions), so we keep this file narrowly
scoped to what MCS/SPA need.

References:
    Politis & Romano (1994), "The Stationary Bootstrap", JASA.
    Newey & West (1987), "A Simple, Positive Semi-Definite,
        Heteroskedasticity and Autocorrelation Consistent Covariance
        Matrix", Econometrica.
"""

from __future__ import annotations

import numpy as np


def stationary_bootstrap_indices(
    n: int,
    expected_block_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """One stationary bootstrap resample of length n (Politis & Romano 1994).

    Block lengths are geometrically distributed with mean
    ``expected_block_length``; the series wraps around so that every index
    has equal resample probability.

    Args:
        n: sample length.
        expected_block_length: mean block length. A common default is
            max(2, n**(1/3)), which matches the asymptotic optimal rate.
        rng: numpy random Generator.

    Returns:
        Integer index vector of length n with values in [0, n).
    """
    p = 1.0 / expected_block_length
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    for t in range(1, n):
        if rng.random() < p:
            idx[t] = rng.integers(0, n)
        else:
            idx[t] = (idx[t - 1] + 1) % n
    return idx


def default_block_length(n: int) -> float:
    """Default mean block length for the stationary bootstrap.

    Returns max(2, n^(1/3)). This matches the Politis-White rate-optimal
    recommendation to first order and is the rule documented in the
    paper's appendix.
    """
    return float(max(2.0, n ** (1.0 / 3.0)))


def newey_west_lrv(x: np.ndarray, q: int) -> float:
    """Bartlett (Newey-West) HAC long-run variance of a 1-D series.

    LRV = gamma_0 + 2 * sum_{k=1..q} (1 - k/(q+1)) * gamma_k

    where gamma_k is the sample autocovariance at lag k. Returns a
    positive float (lower-bounded at a small epsilon to avoid division
    errors downstream).
    """
    n = len(x)
    xc = x - x.mean()
    s = (xc @ xc) / (n - 1)
    for k in range(1, q + 1):
        if k >= n:
            break
        gamma = (xc[k:] @ xc[:-k]) / (n - 1)
        w = 1 - k / (q + 1)
        s += 2 * w * gamma
    return float(max(s, 1e-12))


def default_hac_lags(n: int) -> int:
    """Default Newey-West truncation lag: round(n^(1/3)), at least 1."""
    return max(1, int(round(n ** (1.0 / 3.0))))
