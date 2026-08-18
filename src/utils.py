"""Utility functions for quantitative control and filtering experiments."""

import numpy as np
from numpy.linalg import eigvals
from scipy.linalg import solve_discrete_are
from typing import List, Tuple, Optional


def project_frobenius(M: np.ndarray, radius: float) -> np.ndarray:
    """
    Project M onto the Frobenius ball {M : ||M||_F <= radius}.

    If ||M||_F <= radius, returns M unchanged.
    Otherwise returns M * radius / ||M||_F.

    Args:
        M: array of any shape
        radius: Frobenius ball radius (must be > 0)

    Returns:
        Projected array, same shape as M, dtype float64.
    """
    M = np.asarray(M, dtype=np.float64)
    norm = float(np.sqrt(np.sum(M * M)))
    if norm <= radius:
        return M
    return M * (radius / norm)


def compute_regret(
    learner_losses: np.ndarray,
    benchmark_losses: np.ndarray,
) -> float:
    """
    Compute cumulative regret: sum(learner_losses) - sum(benchmark_losses).

    Args:
        learner_losses: 1-D array of per-step learner losses
        benchmark_losses: 1-D array of per-step benchmark losses

    Returns:
        Scalar float64 regret value.
    """
    return float(np.sum(learner_losses) - np.sum(benchmark_losses))


def compute_normalized_regret(
    regret: float,
    T: int,
    normalization: str = 'log4',
) -> float:
    """
    Compute normalized regret.

    normalization='log4': divide by log(T)^4
    normalization='sqrt': divide by sqrt(T)

    For T <= 1 when normalization='log4', returns NaN.

    Args:
        regret: raw cumulative regret
        T: horizon length
        normalization: 'log4' or 'sqrt'

    Returns:
        Normalized regret as float.
    """
    if normalization == 'log4':
        if T <= 1:
            return float('nan')
        return regret / (np.log(T) ** 4)
    elif normalization == 'sqrt':
        return regret / np.sqrt(T)
    else:
        raise ValueError(f"Unknown normalization: {normalization!r}")


def aggregate_replications(
    values: List[float],
) -> Tuple[float, float, float]:
    """
    Compute (mean, 25th percentile, 75th percentile) from a list of values.

    Args:
        values: list of scalar floats

    Returns:
        Tuple (mean, p25, p75).
    """
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 25)), float(np.percentile(arr, 75))


def get_lagged_outputs(
    y: np.ndarray,
    t: int,
    h: int,
) -> np.ndarray:
    """
    Get lagged outputs [y_{t-1}, y_{t-2}, ..., y_{t-h}] as an array of shape (h, p).

    Zero-pads if the index t-s falls before 0.

    Args:
        y: observations of shape (T, p)
        t: current time step
        h: number of lags to retrieve

    Returns:
        Array of shape (h, p) where lags[s-1] = y[t-s] if t-s >= 0 else 0.
    """
    y = np.asarray(y, dtype=np.float64)
    p = y.shape[1]
    lags = np.zeros((h, p), dtype=np.float64)
    for s in range(1, h + 1):
        idx = t - s
        if idx >= 0:
            lags[s - 1] = y[idx]
    return lags


def compute_spectral_radius(A: np.ndarray) -> float:
    """
    Compute the spectral radius (maximum modulus eigenvalue) of matrix A.

    Args:
        A: square matrix

    Returns:
        Spectral radius as float.
    """
    return float(np.max(np.abs(eigvals(np.asarray(A, dtype=np.float64)))))


def compute_steady_state_riccati(
    A: np.ndarray,
    C: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the steady-state predictor-form Riccati solution Sigma and gain L.

    The predictor-form DARE is:
      Sigma = A Sigma A^T + W - A Sigma C^T (C Sigma C^T + V)^{-1} C Sigma A^T

    Solved via duality: Sigma = solve_discrete_are(A^T, C^T, W, V).

    Args:
        A: state transition matrix (n x n)
        C: observation matrix (p x n)
        W: process noise covariance (n x n)
        V: measurement noise covariance (p x p)

    Returns:
        (Sigma, L) where:
          Sigma: steady-state predictor covariance (n x n)
          L: steady-state Kalman gain A Sigma C^T (C Sigma C^T + V)^{-1} (n x p)
    """
    A = np.asarray(A, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)

    Sigma = solve_discrete_are(A.T, C.T, W, V)
    innov_cov = C @ Sigma @ C.T + V
    L = A @ Sigma @ C.T @ np.linalg.inv(innov_cov)
    return Sigma, L
