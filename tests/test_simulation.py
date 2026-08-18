#!/usr/bin/env python3
"""Tests for simulation module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.simulation import simulate_random_lds, make_boeing_system, compute_stabilizing_gain, simulate_boeing_closed_loop, simulate_scalar_lds
from src.utils import compute_spectral_radius

def test_simulate_random_lds_spectral_radius():
    """Verify rho(A) == 0.9 after rescaling."""
    sim = simulate_random_lds(T=100, n=4, p=2, seed=42)
    rho = compute_spectral_radius(sim['A'])
    assert abs(rho - 0.9) < 1e-10, f"Expected rho=0.9, got {rho}"

def test_simulate_random_lds_shapes():
    """Check output shapes."""
    T = 100
    sim = simulate_random_lds(T=T, n=4, p=2, seed=0)
    assert sim['x'].shape == (T+1, 4)
    assert sim['y'].shape == (T, 2)
    assert sim['A'].shape == (4, 4)
    assert sim['C'].shape == (2, 4)
    assert sim['W'].shape == (4, 4)
    assert sim['V'].shape == (2, 2)

def test_simulate_random_lds_initial_state():
    """Check x_0 = 0."""
    sim = simulate_random_lds(T=50, seed=1)
    assert np.allclose(sim['x'][0], 0.0)

def test_make_boeing_system_shapes():
    """Verify Boeing matrix shapes."""
    A, B, C = make_boeing_system()
    assert A.shape == (4, 4)
    assert B.shape == (4, 2)
    assert C.shape == (3, 4)

def test_make_boeing_system_values():
    """Verify Boeing A matrix specific values."""
    A, B, C = make_boeing_system()
    assert abs(A[0, 0] - 0.99) < 1e-10
    assert abs(A[1, 2] - 4.7) < 1e-10
    assert abs(C[2, 2] - 1.0) < 1e-10

def test_compute_stabilizing_gain_stability():
    """Verify A_cl is stable."""
    A, B, C = make_boeing_system()
    K, A_cl = compute_stabilizing_gain(A, B, C)
    rho = compute_spectral_radius(A_cl)
    assert rho < 1.0, f"A_cl not stable: rho={rho}"
    assert K.shape == (2, 3)
    assert A_cl.shape == (4, 4)

def test_simulate_boeing_closed_loop_shapes():
    """Check Boeing simulation output shapes."""
    A, B, C = make_boeing_system()
    K, A_cl = compute_stabilizing_gain(A, B, C)
    W, V = 0.0025 * np.eye(4), 0.0025 * np.eye(3)
    sim = simulate_boeing_closed_loop(100, A_cl, C, W, V, seed=7)
    assert sim['x'].shape == (101, 4)
    assert sim['y'].shape == (100, 3)
    assert np.allclose(sim['x'][0], 0.0)

def test_simulate_scalar_lds_shapes():
    """Check scalar LDS shapes."""
    T = 200
    sim = simulate_scalar_lds(T, a=0.2, r=1, sigma_w=1.0, sigma_v=0.01, seed=3)
    assert sim['x'].shape == (T+1,)
    assert sim['y'].shape == (T,)
    assert sim['x'][0] == 0.0

def test_simulate_random_lds_reproducible():
    """Check reproducibility with same seed."""
    sim1 = simulate_random_lds(T=50, seed=42)
    sim2 = simulate_random_lds(T=50, seed=42)
    assert np.allclose(sim1['y'], sim2['y'])
    assert np.allclose(sim1['A'], sim2['A'])
