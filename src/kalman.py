"""Predictor-form Kalman filter for vector and scalar linear dynamical systems."""

import numpy as np
from typing import Optional, Dict


def run_kalman_predictor(
    A: np.ndarray,
    C: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
    y: np.ndarray,
    x0_hat: Optional[np.ndarray] = None,
    Sigma0: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Run the one-step-ahead predictor-form Kalman filter.

    Predictor timing convention:
      hat_y_t = C hat_x_t                            (uses y_0, ..., y_{t-1} only)
      L_t     = A Sigma_t C^T (C Sigma_t C^T + V)^{-1}
      hat_x_{t+1} = (A - L_t C) hat_x_t + L_t y_t
      Sigma_{t+1} = A Sigma_t A^T + W - L_t C Sigma_t A^T

    Args:
        A: state transition matrix (n, n)
        C: observation matrix (p, n)
        W: process noise covariance (n, n)
        V: measurement noise covariance (p, p)
        y: observations (T, p)
        x0_hat: initial state estimate (n,), defaults to zeros
        Sigma0: initial predictor covariance (n, n), defaults to zero matrix

    Returns:
        Dict with:
          x_hat:  predicted states (T, n), x_hat[t] uses y_0..y_{t-1}
          y_hat:  predicted outputs (T, p) = C @ x_hat
          gains:  Kalman gains L_t (T, n, p)
          Sigmas: predictor covariances Sigma_t (T, n, n)
    """
    A = np.asarray(A, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    T, p = y.shape
    n = A.shape[0]

    x_hat_cur = np.zeros(n, dtype=np.float64) if x0_hat is None else np.asarray(x0_hat, dtype=np.float64).copy()
    Sigma_cur = np.zeros((n, n), dtype=np.float64) if Sigma0 is None else np.asarray(Sigma0, dtype=np.float64).copy()

    x_hat_out = np.empty((T, n), dtype=np.float64)
    y_hat_out = np.empty((T, p), dtype=np.float64)
    gains_out = np.empty((T, n, p), dtype=np.float64)
    Sigmas_out = np.empty((T, n, n), dtype=np.float64)

    for t in range(T):
        # Store current predictor state and covariance
        x_hat_out[t] = x_hat_cur
        Sigmas_out[t] = Sigma_cur

        # Prediction of output (one-step-ahead)
        y_hat_t = C @ x_hat_cur
        y_hat_out[t] = y_hat_t

        # Kalman gain: L_t = A Sigma_t C^T (C Sigma_t C^T + V)^{-1}
        innov_cov = C @ Sigma_cur @ C.T + V           # (p, p)
        L_t = A @ Sigma_cur @ C.T @ np.linalg.inv(innov_cov)  # (n, p)
        gains_out[t] = L_t

        # State update: hat_x_{t+1} = (A - L_t C) hat_x_t + L_t y_t
        x_hat_cur = (A - L_t @ C) @ x_hat_cur + L_t @ y[t]

        # Covariance update: Sigma_{t+1} = A Sigma_t A^T + W - L_t C Sigma_t A^T
        Sigma_cur = A @ Sigma_cur @ A.T + W - L_t @ (C @ Sigma_cur @ A.T)

    return {"x_hat": x_hat_out, "y_hat": y_hat_out, "gains": gains_out, "Sigmas": Sigmas_out}


def run_scalar_kalman_predictor(
    a: float,
    c: float,
    q: float,
    r: float,
    y: np.ndarray,
    x0_hat: float = 0.0,
    sigma0: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Scalar predictor-form Kalman filter.

    System: x_{t+1} = a x_t + w_t,  w_t ~ N(0, q)
            y_t     = c x_t + v_t,  v_t ~ N(0, r)

    Predictor timing:
      hat_y_t = c * hat_x_t
      l_t     = a * sigma_t * c / (c^2 * sigma_t + r)
      hat_x_{t+1} = (a - l_t * c) * hat_x_t + l_t * y_t
      sigma_{t+1} = a^2 * sigma_t + q - l_t * c * sigma_t * a

    Args:
        a: scalar state transition coefficient
        c: scalar observation coefficient
        q: process noise variance
        r: measurement noise variance
        y: observations (T,)
        x0_hat: initial state estimate, default 0
        sigma0: initial predictor variance, default 0

    Returns:
        Dict with:
          x_hat: predicted states (T,)
          y_hat: predicted outputs (T,) = c * x_hat
    """
    y = np.asarray(y, dtype=np.float64)
    T = y.shape[0]

    x_hat_cur = float(x0_hat)
    sigma_cur = float(sigma0)

    x_hat_out = np.empty(T, dtype=np.float64)
    y_hat_out = np.empty(T, dtype=np.float64)

    for t in range(T):
        x_hat_out[t] = x_hat_cur
        y_hat_out[t] = c * x_hat_cur

        innov_var = c * c * sigma_cur + r
        l_t = a * sigma_cur * c / innov_var

        x_hat_cur = (a - l_t * c) * x_hat_cur + l_t * y[t]
        sigma_cur = a * a * sigma_cur + q - l_t * c * sigma_cur * a

    return {"x_hat": x_hat_out, "y_hat": y_hat_out}
