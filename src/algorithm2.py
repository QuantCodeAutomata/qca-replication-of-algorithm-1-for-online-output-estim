"""Algorithm 2: online projected gradient descent over state filter with sparse queries."""

import numpy as np
from typing import Callable, List, Optional, Dict, Any

from .utils import project_frobenius, get_lagged_outputs


def compute_state_filter_prediction(
    M_t: np.ndarray,
    y_lags: np.ndarray,
) -> np.ndarray:
    """
    Compute the state filter prediction: hat_x_t = sum_{s=1}^h M_{t,s} y_{t-s}.

    Args:
        M_t: filter coefficients (h, n, p)
        y_lags: lagged outputs (h, p), where y_lags[s-1] = y_{t-s} (zero-padded)

    Returns:
        hat_x_t of shape (n,).
    """
    return np.einsum('sij,sj->i', M_t, y_lags)


def compute_state_filter_gradient(
    hat_x_t: np.ndarray,
    x_tilde_t: np.ndarray,
    y_lags: np.ndarray,
) -> np.ndarray:
    """
    Compute the blockwise gradient of tilde_f_t = ||tilde_x_t - hat_x_t||^2 w.r.t. M_t.

    d tilde_f_t / d M_{t,s} = 2 (hat_x_t - tilde_x_t) y_{t-s}^T  for each lag s.

    Args:
        hat_x_t: state filter prediction (n,)
        x_tilde_t: informative state measurement (n,); equals x_t when V_tilde = 0
        y_lags: lagged outputs (h, p)

    Returns:
        Gradient of shape (h, n, p).
    """
    residual = hat_x_t - x_tilde_t                 # (n,)
    return 2.0 * np.einsum('i,sj->sij', residual, y_lags)


def generate_query_schedule(
    T: int,
    tau: int,
    seed: Optional[int] = None,
) -> List[int]:
    """
    Generate a random query schedule by partitioning T steps into blocks of length tau.

    The first floor(T/tau) * tau time steps are divided into floor(T/tau) full blocks,
    each of length tau. One offset is sampled uniformly in {0, ..., tau-1} per block.
    Incomplete tail blocks are ignored.

    Args:
        T: total number of time steps
        tau: block length (query period)
        seed: random seed for reproducibility

    Returns:
        Sorted list of query time indices in {0, ..., T-1}.
    """
    rng = np.random.default_rng(seed)
    n_blocks = T // tau
    query_times: List[int] = []
    for b in range(n_blocks):
        offset = int(rng.integers(0, tau))
        query_times.append(b * tau + offset)
    return sorted(query_times)


def run_algorithm2(
    y: np.ndarray,
    x: np.ndarray,
    query_times: List[int],
    h: int,
    n: int,
    eta_func: Callable[[int], float],
    proj_radius: float,
) -> Dict[str, Any]:
    """
    Run Algorithm 2: online projected gradient descent over state filter M_t,
    updating only at queried time steps.

    For t = 0, ..., T-1:
      1. Form lagged outputs y_{t-1}, ..., y_{t-h} (zero-padded).
      2. Compute hat_x_t(M_t) = sum_s M_{t,s} y_{t-s}.
      3. Record loss ||x[t] - hat_x_t||^2 (always, using the true state).
      4. If t is in query_times:
           - tilde_x_t = x[t]
           - Compute queried loss ||tilde_x_t - hat_x_t||^2.
           - Compute gradient and apply projected gradient step with eta_func(j).
           - Increment query counter j.
      5. If t is not queried: M_{t+1} = M_t.

    Note: eta_func(0) = 0 (first query is a zero-step update per the paper).
          eta_func(j) = 1/j for j >= 1.

    Args:
        y: observations (T, p)
        x: true states (T+1, n); used at queried times for gradient computation
        query_times: sorted list of queried time indices
        h: truncation length (number of lags)
        n: state dimension
        eta_func: callable j -> eta_j for query counter j (0-indexed)
        proj_radius: Frobenius ball radius for projection

    Returns:
        Dict with:
          x_hat:         state filter predictions (T, n)
          losses:        per-step losses (T,) = ||x[t] - hat_x_t||^2
          queried_losses: losses at query times only (list of float)
          query_count:   total number of queries made (int)
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)

    T, p = y.shape
    query_set = set(query_times)

    M_t = np.zeros((h, n, p), dtype=np.float64)

    x_hat_out = np.empty((T, n), dtype=np.float64)
    losses = np.empty(T, dtype=np.float64)
    queried_losses: List[float] = []
    j = 0  # query counter

    for t in range(T):
        y_lags = get_lagged_outputs(y, t, h)

        hat_x_t = compute_state_filter_prediction(M_t, y_lags)
        x_hat_out[t] = hat_x_t

        # Instantaneous loss against true state (always recorded)
        diff = x[t] - hat_x_t
        losses[t] = float(diff @ diff)

        if t in query_set:
            x_tilde_t = x[t]
            q_diff = x_tilde_t - hat_x_t
            queried_losses.append(float(q_diff @ q_diff))

            grad = compute_state_filter_gradient(hat_x_t, x_tilde_t, y_lags)
            eta_j = eta_func(j)
            M_t = project_frobenius(M_t - eta_j * grad, proj_radius)
            j += 1

    return {
        "x_hat": x_hat_out,
        "losses": losses,
        "queried_losses": queried_losses,
        "query_count": j,
    }


def compute_state_filter_radius(
    h: int,
    n: int,
    p: int,
    large_radius: float = 1000.0,
) -> float:
    """
    Compute the projection radius for the state filter.

    Returns a large inactive radius so the projection constraint is never active
    in practice during numerical replication.

    Args:
        h: truncation length
        n: state dimension
        p: output dimension
        large_radius: radius value (default 1000.0)

    Returns:
        proj_radius as float.
    """
    return float(large_radius)
