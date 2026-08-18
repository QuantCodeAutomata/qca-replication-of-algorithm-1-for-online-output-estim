#!/usr/bin/env python3
"""Tests for Kalman filter module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.kalman import run_kalman_predictor, run_scalar_kalman_predictor
from src.simulation import simulate_random_lds, simulate_scalar_lds

def test_kalman_predictor_shapes():
    """Check output shapes of Kalman predictor."""
    sim = simulate_random_lds(T=100, n=4, p=2, seed=42)
    kf = run_kalman_predictor(sim['A'], sim['C'], sim['W'], sim['V'], sim['y'])
    assert kf['x_hat'].shape == (100, 4)
    assert kf['y_hat'].shape == (100, 2)

def test_kalman_predictor_no_lookahead():
    """Verify hat_y[0] does not depend on y[0] (uses y_0..y_{-1} = nothing)."""
    sim = simulate_random_lds(T=50, n=4, p=2, seed=10)
    kf = run_kalman_predictor(sim['A'], sim['C'], sim['W'], sim['V'], sim['y'])
    # hat_x[0] = C @ 0 = 0 since x0_hat=0 and Sigma0=0
    assert np.allclose(kf['x_hat'][0], 0.0, atol=1e-10), "hat_x[0] should be 0 (no past data)"
    assert np.allclose(kf['y_hat'][0], 0.0, atol=1e-10), "hat_y[0] should be 0 (no past data)"

def test_scalar_kalman_predictor_shapes():
    """Check scalar Kalman predictor."""
    T = 100
    sim = simulate_scalar_lds(T, a=0.2, r=1, sigma_w=1.0, sigma_v=0.5, seed=5)
    kf = run_scalar_kalman_predictor(a=0.2, c=1.0, q=1.0, r=0.5, y=sim['y'])
    assert kf['x_hat'].shape == (T,)
    assert kf['y_hat'].shape == (T,)

def test_scalar_kalman_initial_prediction_zero():
    """First scalar Kalman prediction should be 0 with x0_hat=0, sigma0=0."""
    sim = simulate_scalar_lds(100, a=0.2, r=1, sigma_w=1.0, sigma_v=0.5, seed=9)
    kf = run_scalar_kalman_predictor(a=0.2, c=1.0, q=1.0, r=0.5, y=sim['y'])
    assert abs(kf['x_hat'][0]) < 1e-10

def test_kalman_predictor_identity_system():
    """Test with identity-like system."""
    T = 50
    n, p = 2, 2
    A = 0.5 * np.eye(n)
    C = np.eye(p)
    W = 0.1 * np.eye(n)
    V = 0.1 * np.eye(p)
    rng = np.random.default_rng(0)
    y = rng.normal(size=(T, p))
    kf = run_kalman_predictor(A, C, W, V, y)
    assert kf['x_hat'].shape == (T, n)
    # After many steps, prediction should not be zero
    assert not np.allclose(kf['x_hat'][-1], 0.0)
