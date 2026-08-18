#!/usr/bin/env python3
"""Experiment 1: Online Output Estimation Regret Replication.

For each horizon T in T_list, run Algorithm 1 (online gradient descent on an
output filter) against the Kalman predictor benchmark on a randomly generated
stable LDS (n=4, p=2, rho(A)=0.9).  Regret R_y(T) and its normalisation
R_y(T)/log(T)^4 are aggregated over 50 independent replications.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Callable, Dict, List, Tuple

from src.simulation import simulate_random_lds
from src.kalman import run_kalman_predictor
from src.algorithm1 import run_algorithm1, compute_output_filter_radius
from src.utils import (
    compute_regret,
    compute_normalized_regret,
    aggregate_replications,
    compute_spectral_radius,
)

# ---------------------------------------------------------------------------
# Core replication logic
# ---------------------------------------------------------------------------

def run_single_replication(
    T: int,
    h: int,
    proj_radius: float,
    eta_func: Callable[[int], float],
    seed: int,
) -> Tuple[float, float]:
    """Run one replication of exp_1 and return (raw_regret, norm_regret).

    Parameters
    ----------
    T:           Time horizon.
    h:           Filter memory length.
    proj_radius: Projection radius for Algorithm 1.
    eta_func:    Learning-rate schedule eta_func(t).
    seed:        RNG seed for this replication.

    Returns
    -------
    R_y:      Raw regret (scalar).
    R_y_norm: Normalised regret R_y / log(T)^4.
    """
    sim = simulate_random_lds(
        T, n=4, p=2, spectral_radius=0.9,
        W_scale=0.25, V_scale=0.25, seed=seed,
    )

    rho = compute_spectral_radius(sim['A'])
    assert np.isclose(rho, 0.9, atol=1e-3), (
        f"seed={seed}: expected rho(A)=0.9, got {rho:.6f}"
    )

    kf = run_kalman_predictor(
        sim['A'], sim['C'], sim['W'], sim['V'], sim['y']
    )
    alg = run_algorithm1(sim['y'], h, eta_func, proj_radius)

    # Per-timestep squared-prediction losses for the Kalman benchmark
    # sim['y'] and kf['y_hat'] both have shape (T, p=2)
    kf_losses = np.sum((sim['y'] - kf['y_hat']) ** 2, axis=1)  # shape (T,)

    R_y = compute_regret(alg['losses'], kf_losses)
    R_y_norm = compute_normalized_regret(R_y, T, normalization='log4')
    return float(R_y), float(R_y_norm)


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_exp1(
    T_list: List[int] = None,
    n_replications: int = 50,
    results_dir: str = 'results',
) -> pd.DataFrame:
    """Run the full exp_1 experiment across all horizons.

    Parameters
    ----------
    T_list:         List of time horizons to evaluate.
    n_replications: Number of independent seeds per horizon.
    results_dir:    Directory where CSV and PNG files are written.

    Returns
    -------
    DataFrame with per-horizon aggregate statistics.
    """
    if T_list is None:
        T_list = [50, 100, 200, 500, 1000, 2000, 3000]

    os.makedirs(results_dir, exist_ok=True)

    records: List[Dict] = []

    for T in T_list:
        h = max(1, int(np.log(T)))          # natural log, floored
        proj_radius = compute_output_filter_radius(h, p=2, large_radius=1000.0)
        log_T = np.log(T)

        def eta_func(t: int, _log_T: float = log_T) -> float:
            return 0.0 if t == 0 else 1.0 / (_log_T ** 4 * t)

        raw_regrets: List[float] = []
        norm_regrets: List[float] = []

        for rep_idx in range(n_replications):
            seed = T * 1000 + rep_idx
            R_y, R_y_norm = run_single_replication(
                T, h, proj_radius, eta_func, seed
            )
            raw_regrets.append(R_y)
            norm_regrets.append(R_y_norm)

        raw_mean, raw_p25, raw_p75 = aggregate_replications(raw_regrets)
        norm_mean, norm_p25, norm_p75 = aggregate_replications(norm_regrets)

        records.append({
            'T': T,
            'raw_mean': raw_mean,
            'raw_p25': raw_p25,
            'raw_p75': raw_p75,
            'norm_mean': norm_mean,
            'norm_p25': norm_p25,
            'norm_p75': norm_p75,
        })

        print(
            f"T={T:5d}  h={h}  "
            f"R_y: {raw_mean:.2f} [{raw_p25:.2f}, {raw_p75:.2f}]  "
            f"R_y/log^4(T): {norm_mean:.4f} [{norm_p25:.4f}, {norm_p75:.4f}]"
        )

    df = pd.DataFrame(records)

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    csv_path = os.path.join(results_dir, 'exp1_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_exp1(df, results_dir)

    return df


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_exp1(df: pd.DataFrame, results_dir: str) -> None:
    """Produce and save both exp_1 figures."""
    sns.set_style('whitegrid')
    T_vals = df['T'].to_numpy()

    # --- Raw regret ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(T_vals, df['raw_mean'], color='steelblue', linewidth=2, label='Mean $R_y(T)$')
    ax.fill_between(
        T_vals, df['raw_p25'], df['raw_p75'],
        color='steelblue', alpha=0.3, label='IQR (25–75%)',
    )
    ax.set_title('Exp 1 – Raw Output-Prediction Regret vs Horizon')
    ax.set_xlabel('Horizon $T$')
    ax.set_ylabel('Regret $R_y(T)$')
    ax.legend()
    fig.tight_layout()
    raw_path = os.path.join(results_dir, 'exp1_raw_regret.png')
    fig.savefig(raw_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to {raw_path}")

    # --- Normalised regret --------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        T_vals, df['norm_mean'],
        color='steelblue', linewidth=2,
        label=r'Mean $R_y(T)\,/\,\log^4(T)$',
    )
    ax.fill_between(
        T_vals, df['norm_p25'], df['norm_p75'],
        color='steelblue', alpha=0.3, label='IQR (25–75%)',
    )
    ax.set_title(r'Exp 1 – Normalised Regret $R_y(T)\,/\,\log^4(T)$ vs Horizon')
    ax.set_xlabel('Horizon $T$')
    ax.set_ylabel(r'$R_y(T)\,/\,\log^4(T)$')
    ax.legend()
    fig.tight_layout()
    norm_path = os.path.join(results_dir, 'exp1_norm_regret.png')
    fig.savefig(norm_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to {norm_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    results_path = os.path.join(os.path.dirname(__file__), '..', 'results')
    print("=" * 60)
    print("Experiment 1: Online Output Estimation Regret")
    print("=" * 60)
    df = run_exp1(
        T_list=[50, 100, 200, 500, 1000, 2000, 3000],
        n_replications=50,
        results_dir=results_path,
    )
    print("\nSummary:")
    print(df.to_string(index=False))
