#!/usr/bin/env python3
"""Tests for utility functions."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.utils import (
    project_frobenius, compute_regret, compute_normalized_regret,
    aggregate_replications, get_lagged_outputs, compute_spectral_radius,
    compute_steady_state_riccati
)

def test_compute_regret_positive():
    learner = np.array([2.0, 3.0, 4.0])
    benchmark = np.array([1.0, 1.0, 1.0])
    assert compute_regret(learner, benchmark) == pytest.approx(6.0)

def test_compute_regret_negative():
    learner = np.array([1.0, 1.0])
    benchmark = np.array([2.0, 3.0])
    assert compute_regret(learner, benchmark) == pytest.approx(-3.0)

def test_compute_normalized_regret_log4():
    T = 10
    regret = 100.0
    norm = compute_normalized_regret(regret, T, 'log4')
    expected = regret / (np.log(T)**4)
    assert abs(norm - expected) < 1e-10

def test_compute_normalized_regret_sqrt():
    T = 100
    regret = 50.0
    norm = compute_normalized_regret(regret, T, 'sqrt')
    assert abs(norm - 50.0 / 10.0) < 1e-10

def test_compute_normalized_regret_T1_log4_returns_nan():
    norm = compute_normalized_regret(10.0, 1, 'log4')
    assert np.isnan(norm)

def test_aggregate_replications():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, p25, p75 = aggregate_replications(values)
    assert mean == pytest.approx(3.0)
    assert p25 <= mean <= p75

def test_get_lagged_outputs_zero_padding():
    T, p = 10, 2
    y = np.ones((T, p)) * np.arange(T).reshape(-1, 1)
    h = 4
    lags = get_lagged_outputs(y, t=2, h=h)
    assert lags.shape == (h, p)
    # y[t-1] = y[1], y[t-2] = y[0], y[t-3] = 0, y[t-4] = 0
    assert np.allclose(lags[0], y[1])  # y_{t-1}
    assert np.allclose(lags[1], y[0])  # y_{t-2}
    assert np.allclose(lags[2], 0.0)   # y_{t-3} = 0 (zero-padded)
    assert np.allclose(lags[3], 0.0)   # y_{t-4} = 0 (zero-padded)

def test_get_lagged_outputs_no_padding_needed():
    T, p, h = 20, 2, 3
    y = np.random.default_rng(0).normal(size=(T, p))
    t = 15
    lags = get_lagged_outputs(y, t=t, h=h)
    assert np.allclose(lags[0], y[t-1])
    assert np.allclose(lags[1], y[t-2])
    assert np.allclose(lags[2], y[t-3])

def test_compute_spectral_radius():
    A = np.array([[0.5, 0.0], [0.0, 0.3]])
    rho = compute_spectral_radius(A)
    assert abs(rho - 0.5) < 1e-10

def test_compute_spectral_radius_complex_eigenvalues():
    A = np.array([[0.0, -0.5], [0.5, 0.0]])
    rho = compute_spectral_radius(A)
    assert abs(rho - 0.5) < 1e-10

def test_compute_steady_state_riccati_positive_definite():
    A = 0.9 * np.eye(4)
    C = np.eye(2, 4)
    W = 0.25 * np.eye(4)
    V = 0.25 * np.eye(2)
    Sigma, L = compute_steady_state_riccati(A, C, W, V)
    # Sigma should be positive definite
    eigvals = np.linalg.eigvals(Sigma)
    assert np.all(eigvals.real > 0), "Riccati solution should be positive definite"
