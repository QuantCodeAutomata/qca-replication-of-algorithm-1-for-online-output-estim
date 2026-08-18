"""Algorithm 1: online projected gradient descent over truncated output filter."""

import numpy as np
from typing import Callable, Dict, Any

from .utils import project_frobenius, get_lagged_outputs


def compute_output_filter_prediction(
    N_t: np.ndarray,
    y_lags: np.ndarray,
) -> np.ndarray:
    """
    Compute the learner's output prediction: hat_y_t = sum_{s=1}^h N_{t,s} y_{t-s}.

    Args:
        N_t: filter coefficients (h, p, p)
        y_lags: lagged outputs (h, p), where y_lags[s-1] = y_{t-s} (zero-padded)

    Returns:
        hat_y_t of shape (p,).
    """
    # Einsum: sum over lag index s and input-dimension j: N_t[s, i, j] * y_lags[s, j]
    return np.einsum('sij,sj->i', N_t, y_lags)


def compute_output_filter_gradient(
    hat_y_t: np.ndarray,
    y_t: np.ndarray,
    y_lags: np.ndarray,
) -> np.ndarray:
    """
    Compute the blockwise gradient of f_t(N_t) = ||y_t - hat_y_t||^2 w.r.t. N_t.

    d f_t / d N_{t,s} = 2 (hat_y_t - y_t) y_{t-s}^T  for each lag s.

    Args:
        hat_y_t: learner prediction (p,)
        y_t: true output at time t (p,)
        y_lags: lagged outputs (h, p), y_lags[s-1] = y_{t-s}

    Returns:
        Gradient of shape (h, p, p).
    """
    residual = hat_y_t - y_t                       # (p,)
    # Outer product over lags: grad[s] = 2 * residual outer y_lags[s]
    return 2.0 * np.einsum('i,sj->sij', residual, y_lags)


def run_algorithm1(
    y: np.ndarray,
    h: int,
    eta_func: Callable[[int], float],
    proj_radius: float,
) -> Dict[str, Any]:
    """
    Run Algorithm 1: online projected gradient descent over output filter N_t.

    For t = 0, ..., T-1:
      1. Form lagged outputs y_{t-1}, ..., y_{t-h} (zero-padded for t-s < 0).
      2. Compute hat_y_t(N_t) = sum_s N_{t,s} y_{t-s}.
      3. Observe y_t, compute loss f_t = ||y_t - hat_y_t||^2.
      4. Compute gradient d f_t / d N_{t,s}.
      5. Update N_{t+1} = project(N_t - eta_t * grad, radius=proj_radius).

    Args:
        y: observations (T, p)
        h: truncation length (number of lags)
        eta_func: callable t -> eta_t; eta_func(0) should return 0.0
        proj_radius: Frobenius ball radius for projection

    Returns:
        Dict with:
          y_hat:     learner predictions (T, p)
          losses:    per-step squared losses (T,)
          N_history: filter history (T+1, h, p, p)
    """
    y = np.asarray(y, dtype=np.float64)
    T, p = y.shape

    N_t = np.zeros((h, p, p), dtype=np.float64)
    N_history = np.zeros((T + 1, h, p, p), dtype=np.float64)
    N_history[0] = N_t

    y_hat = np.empty((T, p), dtype=np.float64)
    losses = np.empty(T, dtype=np.float64)

    for t in range(T):
        y_lags = get_lagged_outputs(y, t, h)

        hat_y_t = compute_output_filter_prediction(N_t, y_lags)
        y_hat[t] = hat_y_t

        y_t = y[t]
        diff = y_t - hat_y_t
        losses[t] = float(diff @ diff)

        grad = compute_output_filter_gradient(hat_y_t, y_t, y_lags)

        eta_t = eta_func(t)
        N_t = project_frobenius(N_t - eta_t * grad, proj_radius)
        N_history[t + 1] = N_t

    return {"y_hat": y_hat, "losses": losses, "N_history": N_history}


def compute_output_filter_radius(
    h: int,
    p: int,
    large_radius: float = 1000.0,
) -> float:
    """
    Compute the projection radius for the output filter.

    For numerical replication, returns a large inactive radius so the projection
    constraint is never active in practice.

    Documented as: K_N = {N : ||N||_F <= large_radius}.

    Args:
        h: truncation length
        p: output dimension
        large_radius: radius value (default 1000.0)

    Returns:
        proj_radius as float.
    """
    return float(large_radius)
