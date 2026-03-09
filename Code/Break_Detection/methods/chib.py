"""Bayesian Break Date Detection using Chib's Method.

Estimates posterior probabilities of break dates using a Bayesian approach.

Reference:
    Chib, S. (1998). Estimation and comparison of multiple change-point models.
    Journal of Econometrics, 86(2), 221-241.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp


@dataclass
class ChibResult:
    """Result of Chib's Bayesian break detection."""

    # Posterior probabilities for each potential break date
    break_posteriors: np.ndarray  # (T,) probability of break at each t

    # Most likely break dates
    map_break_dates: List[int]

    # Number of breaks (posterior mode)
    n_breaks: int

    # Posterior probability of k breaks
    n_breaks_posterior: Dict[int, float]

    # Log marginal likelihood
    log_marginal_likelihood: float

    # Regime parameters (if estimated)
    regime_means: Optional[List[float]] = None
    regime_variances: Optional[List[float]] = None


def _log_likelihood_segment(
    y: np.ndarray,
    start: int,
    end: int,
) -> float:
    """Compute log-likelihood of a segment assuming normal distribution.

    Args:
        y: Time series.
        start: Start index (inclusive).
        end: End index (exclusive).

    Returns:
        Log-likelihood of segment.
    """
    if end <= start:
        return -np.inf

    segment = y[start:end]
    n = len(segment)

    if n < 2:
        return -np.inf

    mean = np.mean(segment)
    var = np.var(segment, ddof=1)

    if var < 1e-10:
        var = 1e-10

    # Normal log-likelihood
    ll = -0.5 * n * np.log(2 * np.pi * var) - 0.5 * np.sum((segment - mean) ** 2) / var

    return ll


def _forward_filter(
    y: np.ndarray,
    max_breaks: int,
    min_segment: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Forward filtering pass for break detection.

    Computes P(y_{1:t}, k breaks, last break at s | model).

    Args:
        y: Time series.
        max_breaks: Maximum number of breaks.
        min_segment: Minimum segment length.

    Returns:
        Tuple of (log_alpha, log_likelihood_matrix).
    """
    T = len(y)

    # log_alpha[t, k] = log P(y_{1:t}, k breaks up to t)
    log_alpha = np.full((T + 1, max_breaks + 1), -np.inf)
    log_alpha[0, 0] = 0.0  # Start with no breaks

    # Precompute segment log-likelihoods
    log_lik = np.full((T + 1, T + 1), -np.inf)
    for s in range(T):
        for e in range(s + min_segment, T + 1):
            log_lik[s, e] = _log_likelihood_segment(y, s, e)

    # Forward pass
    for t in range(min_segment, T + 1):
        # No breaks: single segment from 0 to t
        log_alpha[t, 0] = log_lik[0, t]

        # k breaks
        for k in range(1, min(max_breaks + 1, t // min_segment + 1)):
            # Sum over possible last break positions
            log_probs = []
            for s in range(k * min_segment, t - min_segment + 1):
                # Break at s, segment from s to t
                lp = log_alpha[s, k - 1] + log_lik[s, t]
                if not np.isinf(lp):
                    log_probs.append(lp)

            if log_probs:
                log_alpha[t, k] = logsumexp(log_probs)

    return log_alpha, log_lik


def _backward_sampling(
    log_alpha: np.ndarray,
    log_lik: np.ndarray,
    n_breaks: int,
    min_segment: int = 10,
    n_samples: int = 1000,
    random_state: int = 42,
) -> np.ndarray:
    """Backward sampling to get break date posteriors.

    Args:
        log_alpha: Forward filter output.
        log_lik: Segment log-likelihoods.
        n_breaks: Number of breaks to sample.
        min_segment: Minimum segment length.
        n_samples: Number of posterior samples.
        random_state: Random seed.

    Returns:
        Array of shape (n_samples, n_breaks) with sampled break dates.
    """
    np.random.seed(random_state)
    T = log_alpha.shape[0] - 1

    if n_breaks == 0:
        return np.array([]).reshape(n_samples, 0)

    samples = np.zeros((n_samples, n_breaks), dtype=int)

    for sample_idx in range(n_samples):
        breaks = []
        current_end = T

        for k in range(n_breaks, 0, -1):
            # Sample break position k given later breaks
            log_probs = []
            positions = []

            for s in range(k * min_segment, current_end - min_segment + 1):
                lp = log_alpha[s, k - 1] + log_lik[s, current_end]
                if not np.isinf(lp):
                    log_probs.append(lp)
                    positions.append(s)

            if not log_probs:
                break

            # Normalize and sample
            log_probs = np.array(log_probs)
            probs = np.exp(log_probs - logsumexp(log_probs))
            chosen_idx = np.random.choice(len(positions), p=probs)
            chosen_pos = positions[chosen_idx]

            breaks.append(chosen_pos)
            current_end = chosen_pos

        # Reverse to get chronological order
        breaks = breaks[::-1]
        if len(breaks) == n_breaks:
            samples[sample_idx] = breaks

    return samples


def chib_break_detection(
    y: np.ndarray,
    max_breaks: int = 3,
    min_segment: int = 10,
    n_samples: int = 1000,
    random_state: int = 42,
) -> ChibResult:
    """Detect structural breaks using Chib's Bayesian method.

    Args:
        y: Time series (1D array).
        max_breaks: Maximum number of breaks to consider.
        min_segment: Minimum observations per regime.
        n_samples: Number of posterior samples.
        random_state: Random seed.

    Returns:
        ChibResult with posterior break probabilities.
    """
    T = len(y)

    if T < 2 * min_segment:
        return ChibResult(
            break_posteriors=np.zeros(T),
            map_break_dates=[],
            n_breaks=0,
            n_breaks_posterior={0: 1.0},
            log_marginal_likelihood=_log_likelihood_segment(y, 0, T),
        )

    # Forward filter
    log_alpha, log_lik = _forward_filter(y, max_breaks, min_segment)

    # Posterior over number of breaks
    # P(k breaks | y) ∝ P(y | k breaks) * P(k breaks)
    # Using uniform prior over k
    log_marginal_k = log_alpha[T, :max_breaks + 1]
    log_marginal_k_valid = log_marginal_k[~np.isinf(log_marginal_k)]

    if len(log_marginal_k_valid) == 0:
        return ChibResult(
            break_posteriors=np.zeros(T),
            map_break_dates=[],
            n_breaks=0,
            n_breaks_posterior={0: 1.0},
            log_marginal_likelihood=-np.inf,
        )

    # Normalize
    log_normalizer = logsumexp(log_marginal_k_valid)
    n_breaks_posterior = {}
    for k in range(max_breaks + 1):
        if not np.isinf(log_marginal_k[k]):
            n_breaks_posterior[k] = float(np.exp(log_marginal_k[k] - log_normalizer))
        else:
            n_breaks_posterior[k] = 0.0

    # MAP number of breaks
    map_n_breaks = max(n_breaks_posterior, key=n_breaks_posterior.get)

    # Log marginal likelihood
    log_marginal_likelihood = float(log_normalizer)

    # Sample break dates for MAP number of breaks
    if map_n_breaks > 0:
        samples = _backward_sampling(
            log_alpha, log_lik, map_n_breaks, min_segment, n_samples, random_state
        )

        # Compute break posteriors (probability of break at each t)
        break_posteriors = np.zeros(T)
        for sample in samples:
            for break_date in sample:
                if 0 <= break_date < T:
                    break_posteriors[break_date] += 1
        break_posteriors /= n_samples

        # MAP break dates (modes of marginal posteriors)
        map_break_dates = []
        for k in range(map_n_breaks):
            col = samples[:, k]
            if len(col) > 0:
                # Use mode
                values, counts = np.unique(col, return_counts=True)
                map_break_dates.append(int(values[np.argmax(counts)]))
    else:
        break_posteriors = np.zeros(T)
        map_break_dates = []

    # Estimate regime parameters
    regime_means = []
    regime_variances = []

    breaks_with_ends = [0] + map_break_dates + [T]
    for i in range(len(breaks_with_ends) - 1):
        start, end = breaks_with_ends[i], breaks_with_ends[i + 1]
        segment = y[start:end]
        if len(segment) > 0:
            regime_means.append(float(np.mean(segment)))
            regime_variances.append(float(np.var(segment, ddof=1) if len(segment) > 1 else 0))

    return ChibResult(
        break_posteriors=break_posteriors,
        map_break_dates=map_break_dates,
        n_breaks=map_n_breaks,
        n_breaks_posterior=n_breaks_posterior,
        log_marginal_likelihood=log_marginal_likelihood,
        regime_means=regime_means,
        regime_variances=regime_variances,
    )


def chib_summary(result: ChibResult) -> Dict:
    """Convert Chib result to summary dictionary.

    Args:
        result: ChibResult.

    Returns:
        Summary dictionary for JSON serialization.
    """
    return {
        "method": "chib_bayesian",
        "n_breaks": result.n_breaks,
        "map_break_dates": result.map_break_dates,
        "n_breaks_posterior": result.n_breaks_posterior,
        "log_marginal_likelihood": result.log_marginal_likelihood,
        "regime_means": result.regime_means,
        "regime_variances": result.regime_variances,
        "high_probability_breaks": [
            int(i) for i, p in enumerate(result.break_posteriors) if p > 0.5
        ],
    }
