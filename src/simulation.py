"""Simulation routines for linear dynamical systems and the Boeing 747 model."""

import numpy as np
from numpy.linalg import eigvals, pinv
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize
from typing import Optional, Tuple, Dict, Any

from .utils import compute_spectral_radius


def simulate_random_lds(
    T: int,
    n: int = 4,
    p: int = 2,
    spectral_radius: float = 0.9,
    W_scale: float = 0.25,
    V_scale: float = 0.25,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Simulate a random linear dynamical system:
      x_{t+1} = A x_t + w_t,  x_0 = 0
      y_t     = C x_t + v_t

    A is drawn with iid Uniform(0,1) entries and rescaled so rho(A) = spectral_radius.
    C is drawn with iid Uniform(0,1) entries.
    W = W_scale * I_n,  V = V_scale * I_p.

    Args:
        T: number of time steps
        n: state dimension
        p: output dimension
        spectral_radius: desired spectral radius for A
        W_scale: process noise scale (W = W_scale * I)
        V_scale: measurement noise scale (V = V_scale * I)
        seed: random seed for reproducibility

    Returns:
        Dict with keys:
          A: state matrix (n, n)
          C: output matrix (p, n)
          W: process noise covariance (n, n)
          V: measurement noise covariance (p, p)
          x: state trajectory (T+1, n), x[0] = 0
          y: observations (T, p)
          rng: numpy Generator used
    """
    rng = np.random.default_rng(seed)

    A = rng.uniform(0.0, 1.0, size=(n, n))
    rho = compute_spectral_radius(A)
    A = A * (spectral_radius / rho)

    C = rng.uniform(0.0, 1.0, size=(p, n))

    W = W_scale * np.eye(n, dtype=np.float64)
    V = V_scale * np.eye(p, dtype=np.float64)

    W_std = np.sqrt(W_scale)
    V_std = np.sqrt(V_scale)

    x = np.zeros((T + 1, n), dtype=np.float64)
    y = np.zeros((T, p), dtype=np.float64)

    for t in range(T):
        w_t = W_std * rng.standard_normal(n)
        v_t = V_std * rng.standard_normal(p)
        x[t + 1] = A @ x[t] + w_t
        y[t] = C @ x[t] + v_t

    return {"A": A, "C": C, "W": W, "V": V, "x": x, "y": y, "rng": rng}


def make_boeing_system() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the Boeing 747 discrete-time matrices A (4x4), B (4x2), C (3x4).

    Returns:
        Tuple (A, B, C) with:
          A: state transition matrix (4, 4)
          B: input matrix (4, 2)
          C: output matrix (3, 4)
    """
    A = np.array(
        [
            [0.99,  0.03, -0.02, -0.32],
            [0.01,  0.47,  4.70,  0.00],
            [0.02, -0.06,  0.40,  0.00],
            [0.01, -0.04,  0.72,  0.99],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            [ 0.01,  0.99],
            [-3.44,  1.66],
            [-0.83,  0.44],
            [-0.47,  0.25],
        ],
        dtype=np.float64,
    )
    C = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
        ],
        dtype=np.float64,
    )
    return A, B, C


def compute_stabilizing_gain(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute output-feedback gain K (m x p) such that A_cl = A + B @ K @ C is stable.

    Strategy:
      1. Solve discrete LQR (Q = I_n, R = I_m) via DARE to obtain state-feedback gain K_sf.
      2. Approximate output-feedback: K = K_sf @ pinv(C), so K @ C ≈ K_sf.
      3. If rho(A_cl) >= 1, fall back to numerical optimisation (Nelder-Mead) directly
         minimising rho(A + B @ K_vec @ C) over the entries of K.

    Args:
        A: state matrix (n, n)
        B: input matrix (n, m)
        C: output matrix (p, n)

    Returns:
        (K, A_cl) where A_cl = A + B @ K @ C and rho(A_cl) < 1.

    Raises:
        AssertionError: if the returned A_cl is not stable.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)

    n, m = A.shape[0], B.shape[1]
    p = C.shape[0]

    Q = np.eye(n, dtype=np.float64)
    R = np.eye(m, dtype=np.float64)

    P = solve_discrete_are(A, B, Q, R)
    # Standard LQR gain: u = -K_sf x  =>  A_cl_sf = A - B @ K_sf
    K_sf_standard = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)  # (m, n)
    # Negate so that A + B @ K_sf_neg is stable (equivalent to A - B @ K_sf_standard)
    K_sf_neg = -K_sf_standard  # (m, n)

    # Output feedback approximation: K @ C ≈ K_sf_neg  =>  K = K_sf_neg @ pinv(C)
    K = K_sf_neg @ pinv(C)  # (m, p)
    A_cl = A + B @ K @ C

    if compute_spectral_radius(A_cl) < 1.0:
        assert compute_spectral_radius(A_cl) < 1.0
        return K, A_cl

    # Fallback: numerical optimisation
    def objective(k_vec: np.ndarray) -> float:
        K_try = k_vec.reshape(m, p)
        A_try = A + B @ K_try @ C
        return compute_spectral_radius(A_try)

    k0 = K.ravel()
    result = minimize(objective, k0, method='Nelder-Mead',
                      options={'maxiter': 100_000, 'xatol': 1e-8, 'fatol': 1e-8})
    K = result.x.reshape(m, p)
    A_cl = A + B @ K @ C

    assert compute_spectral_radius(A_cl) < 1.0, (
        f"Failed to find stabilising gain; rho(A_cl) = {compute_spectral_radius(A_cl):.6f}"
    )
    return K, A_cl


def simulate_boeing_closed_loop(
    T: int,
    A_cl: np.ndarray,
    C: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Simulate the closed-loop autonomous system:
      x_{t+1} = A_cl x_t + w_t,  x_0 = 0
      y_t     = C x_t + v_t

    Args:
        T: number of time steps
        A_cl: closed-loop state matrix (n, n)
        C: output matrix (p, n)
        W: process noise covariance (n, n)
        V: measurement noise covariance (p, p)
        seed: random seed

    Returns:
        Dict with keys:
          x: state trajectory (T+1, n)
          y: observations (T, p)
    """
    A_cl = np.asarray(A_cl, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)

    n = A_cl.shape[0]
    p = C.shape[0]

    rng = np.random.default_rng(seed)
    W_chol = np.linalg.cholesky(W)
    V_chol = np.linalg.cholesky(V)

    x = np.zeros((T + 1, n), dtype=np.float64)
    y = np.zeros((T, p), dtype=np.float64)

    for t in range(T):
        w_t = W_chol @ rng.standard_normal(n)
        v_t = V_chol @ rng.standard_normal(p)
        x[t + 1] = A_cl @ x[t] + w_t
        y[t] = C @ x[t] + v_t

    return {"x": x, "y": y}


def simulate_scalar_lds(
    T: int,
    a: float,
    r: float,
    sigma_w: float,
    sigma_v: float,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Simulate a scalar LDS for experiment 3:
      x_{t+1} = a x_t + w_t   where w_t = r * w_tilde,  w_tilde ~ N(0, sigma_w^2)
      y_t     = c x_t + v_t   where c = 1/r,             v_t ~ N(0, sigma_v^2)
    x_0 = 0.

    Args:
        T: number of time steps
        a: scalar state transition coefficient
        r: noise / output scaling parameter
        sigma_w: standard deviation of process noise w_tilde
        sigma_v: standard deviation of measurement noise v_t
        seed: random seed

    Returns:
        Dict with keys:
          x: state trajectory (T+1,)
          y: observations (T,)
          a, r, c, sigma_w, sigma_v: system parameters
    """
    rng = np.random.default_rng(seed)
    c = 1.0 / r

    x = np.zeros(T + 1, dtype=np.float64)
    y = np.zeros(T, dtype=np.float64)

    for t in range(T):
        w_tilde = rng.standard_normal()
        v_t = sigma_v * rng.standard_normal()
        x[t + 1] = a * x[t] + r * (sigma_w * w_tilde)
        y[t] = c * x[t] + v_t

    return {"x": x, "y": y, "a": a, "r": r, "c": c, "sigma_w": sigma_w, "sigma_v": sigma_v}
