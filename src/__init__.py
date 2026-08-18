"""Core library for quantitative control and filtering experiment replication."""

from .simulation import (
    simulate_random_lds,
    make_boeing_system,
    compute_stabilizing_gain,
    simulate_boeing_closed_loop,
    simulate_scalar_lds,
)
from .kalman import run_kalman_predictor, run_scalar_kalman_predictor
from .algorithm1 import run_algorithm1, compute_output_filter_radius
from .algorithm2 import run_algorithm2, generate_query_schedule, compute_state_filter_radius
from .utils import (
    project_frobenius,
    compute_regret,
    compute_normalized_regret,
    aggregate_replications,
    get_lagged_outputs,
    compute_spectral_radius,
    compute_steady_state_riccati,
)

__all__ = [
    "simulate_random_lds",
    "make_boeing_system",
    "compute_stabilizing_gain",
    "simulate_boeing_closed_loop",
    "simulate_scalar_lds",
    "run_kalman_predictor",
    "run_scalar_kalman_predictor",
    "run_algorithm1",
    "compute_output_filter_radius",
    "run_algorithm2",
    "generate_query_schedule",
    "compute_state_filter_radius",
    "project_frobenius",
    "compute_regret",
    "compute_normalized_regret",
    "aggregate_replications",
    "get_lagged_outputs",
    "compute_spectral_radius",
    "compute_steady_state_riccati",
]

