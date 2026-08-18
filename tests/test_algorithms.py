#!/usr/bin/env python3
"""Tests for Algorithm 1 and Algorithm 2."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.algorithm1 import run_algorithm1, compute_output_filter_prediction, compute_output_filter_gradient
from src.algorithm2 import run_algorithm2, generate_query_schedule, compute_state_filter_prediction
from src.utils import project_frobenius

def test_run_algorithm1_shapes():
    """Check Algorithm 1 output shapes."""
    T, p = 100, 2
    rng = np.random.default_rng(0)
    y = rng.normal(size=(T, p))
    h = max(1, int(np.log(T)))
    eta_func = lambda t: 0.0 if t == 0 else 1.0 / (np.log(T)**4 * t)
    alg = run_algorithm1(y, h=h, eta_func=eta_func, proj_radius=1000.0)
    assert alg['y_hat'].shape == (T, p)
    assert alg['losses'].shape == (T,)

def test_algorithm1_losses_nonnegative():
    """Losses must be non-negative."""
    T, p = 50, 2
    rng = np.random.default_rng(1)
    y = rng.normal(size=(T, p))
    h = 3
    eta_func = lambda t: 0.0 if t == 0 else 0.01 / (t + 1)
    alg = run_algorithm1(y, h=h, eta_func=eta_func, proj_radius=1000.0)
    assert np.all(alg['losses'] >= 0.0)

def test_algorithm1_zero_learning_rate():
    """With eta=0 always, predictions should remain 0 (N stays 0)."""
    T, p = 30, 2
    rng = np.random.default_rng(2)
    y = rng.normal(size=(T, p))
    h = 2
    eta_func = lambda t: 0.0
    alg = run_algorithm1(y, h=h, eta_func=eta_func, proj_radius=1000.0)
    assert np.allclose(alg['y_hat'], 0.0), "With zero LR, predictions should stay 0"

def test_project_frobenius_inside():
    """Vector inside ball should be returned unchanged."""
    M = np.array([[0.1, 0.2], [0.3, 0.4]])
    radius = 10.0
    M_proj = project_frobenius(M, radius)
    assert np.allclose(M_proj, M)

def test_project_frobenius_outside():
    """Vector outside ball should be projected to boundary."""
    M = np.array([[3.0, 4.0]])
    radius = 1.0
    M_proj = project_frobenius(M, radius)
    assert abs(np.linalg.norm(M_proj, 'fro') - 1.0) < 1e-10

def test_generate_query_schedule_count():
    """Query count should equal floor(T/tau)."""
    T, tau = 100, 10
    queries = generate_query_schedule(T, tau, seed=0)
    expected_count = T // tau
    assert len(queries) == expected_count

def test_generate_query_schedule_range():
    """All query times should be in [0, T-1]."""
    T, tau = 200, 15
    queries = generate_query_schedule(T, tau, seed=5)
    assert all(0 <= q < T for q in queries)

def test_generate_query_schedule_one_per_block():
    """Each block should contain exactly one query."""
    T, tau = 50, 5
    queries = generate_query_schedule(T, tau, seed=3)
    n_blocks = T // tau
    for i in range(n_blocks):
        block_queries = [q for q in queries if i * tau <= q < (i+1) * tau]
        assert len(block_queries) == 1, f"Block {i} has {len(block_queries)} queries"

def test_run_algorithm2_shapes():
    """Check Algorithm 2 output shapes."""
    T, n, p = 100, 4, 3
    rng = np.random.default_rng(42)
    y = rng.normal(size=(T, p))
    x = rng.normal(size=(T+1, n))
    h = max(1, int(np.log(T)))
    tau = max(int(np.sqrt(T)), h)
    queries = generate_query_schedule(T, tau, seed=0)
    eta_func = lambda j: 0.0 if j == 0 else 1.0 / j
    alg = run_algorithm2(y, x, queries, h=h, n=n, eta_func=eta_func, proj_radius=1000.0)
    assert alg['x_hat'].shape == (T, n)
    assert alg['losses'].shape == (T,)

def test_algorithm2_losses_nonnegative():
    """State losses must be non-negative."""
    T, n, p = 50, 4, 3
    rng = np.random.default_rng(7)
    y = rng.normal(size=(T, p))
    x = rng.normal(size=(T+1, n))
    h = 3
    queries = generate_query_schedule(T, 5, seed=1)
    eta_func = lambda j: 0.0 if j == 0 else 0.1 / j
    alg = run_algorithm2(y, x, queries, h=h, n=n, eta_func=eta_func, proj_radius=1000.0)
    assert np.all(alg['losses'] >= 0.0)

def test_algorithm2_no_queries():
    """With no queries, M stays zero, predictions stay zero."""
    T, n, p = 30, 4, 3
    rng = np.random.default_rng(8)
    y = rng.normal(size=(T, p))
    x = rng.normal(size=(T+1, n))
    h = 2
    eta_func = lambda j: 0.0 if j == 0 else 1.0 / j
    alg = run_algorithm2(y, x, query_times=[], h=h, n=n, eta_func=eta_func, proj_radius=1000.0)
    assert np.allclose(alg['x_hat'], 0.0), "No queries => M stays 0 => predictions stay 0"
