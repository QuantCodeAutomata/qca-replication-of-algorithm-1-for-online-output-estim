#!/usr/bin/env python3
"""Experiment 3: State-Estimation Impossibility Without Informative Queries.

Illustrates that without state queries a trivial zero estimator (hat_x_t = 0)
incurs regret that grows linearly with horizon T against the Kalman state
predictor, matching the theoretical lower bound.

Scalar system
-------------
  x_{t+1} = a x_t + w_t,   w_t = r * w_tilde,  w_tilde ~ N(0, sigma_w)
  y_t      = c x_t + v_t,   v_t ~ N(0, sigma_v)

Parameters
----------
  a       = 0.2  (fixed)
  r       ~ Uniform({1, 4, -2}) sampled fresh each replication
  c       = 1 / r
  q       = r^2 * sigma_w   (process-noise variance passed to Kalman)
  sigma_w = 1.0  (process-noise base variance; kept fixed so that the
                  analytical lower bound 6*T*sigma_w has a clean form)
  sigma_v = 1 / T (measurement noise shrinks with T, making queries
                   progressively more informative — yet no queries are
                   made by the zero estimator)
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
from typing import Dict, List, Tuple

from src.simulation import simulate_scalar_lds
from src.kalman import run_scalar_kalman_predictor
from src.utils import compute_regret, aggregate_replications

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

A_SCALAR: float = 0.2       # state-transition coefficient
SIGMA_W: float = 1.0        # base process-noise variance (see module docstring)
R_CHOICES: List[int] = [1, 4, -2]  # output-scaling factors

# ---------------------------------------------------------------------------
# Analytical lower bound
# ---------------------------------------------------------------------------

def analytical_lower_bound(T: int, sigma_w: float = SIGMA_W) -> float:
    """Theoretical lower bound on zero-estimator regret for horizon T.

    From the paper's proof:
        LB(T) = 6 * T * sigma_w  -  (56 + 50 * sigma_w) / (1875 * sigma_w)

    Parameters
    ----------
    T:       Time horizon.
    sigma_w: Process-noise base variance.

    Returns
    -------
    Lower-bound value (scalar).
    """
    return 6.0 * T * sigma_w - (56.0 + 50.0 * sigma_w) / (1875.0 * sigma_w)


# ---------------------------------------------------------------------------
# Core replication logic
# ---------------------------------------------------------------------------

def run_single_replication(T: int, seed: int) -> Tuple[float, float]:
    """Run one replication of exp_3 and return (raw_regret, norm_regret).

    The zero estimator never uses y_t: it simply predicts hat_x_t = 0
    for every t, valid because no informative state queries are made.

    Parameters
    ----------
    T:    Time horizon.
    seed: RNG seed (used both to sample r and to drive the simulation).

    Returns
    -------
    R_z:      Raw regret sum(zero_losses) - sum(kf_losses).
    R_z_norm: Normalised regret R_z / T.
    """
    rng = np.random.default_rng(seed)
    r_scale: int = int(rng.choice(R_CHOICES))

    a: float = A_SCALAR
    c: float = 1.0 / r_scale
    sigma_v: float = 1.0 / T
    # Process-noise variance for the Kalman filter: Var(w_t) = r^2 * sigma_w
    q: float = float(r_scale ** 2) * SIGMA_W

    sim: Dict = simulate_scalar_lds(T, a, r_scale, SIGMA_W, sigma_v, seed=seed)

    # Kalman predictor with true model parameters
    # run_scalar_kalman_predictor(a, c, q, r, y) where r here is sigma_v
    kf: Dict = run_scalar_kalman_predictor(a, c, q, sigma_v, sim['y'])

    # State sequence x_0, ..., x_{T-1}  (sim['x'] has shape (T+1,))
    x_true = sim['x'][0:T]

    # Zero-estimator: hat_x_t = 0 for all t  →  loss = x_t^2
    zero_losses = x_true ** 2

    # Kalman benchmark: squared state-prediction error
    kf_losses = (x_true - kf['x_hat']) ** 2

    R_z = compute_regret(zero_losses, kf_losses)
    R_z_norm = R_z / T
    return float(R_z), float(R_z_norm)


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_exp3(
    T_list: List[int] = None,
    n_replications: int = 50,
    results_dir: str = 'results',
) -> pd.DataFrame:
    """Run the full exp_3 impossibility illustration.

    Parameters
    ----------
    T_list:         List of time horizons to evaluate.
    n_replications: Number of independent replications per horizon.
    results_dir:    Directory where CSV and PNG files are written.

    Returns
    -------
    DataFrame with per-horizon aggregate statistics and analytical lower bound.
    """
    if T_list is None:
        T_list = [50, 100, 200, 500, 1000, 2000, 3000]

    os.makedirs(results_dir, exist_ok=True)

    records: List[Dict] = []

    for T in T_list:
        raw_regrets: List[float] = []
        norm_regrets: List[float] = []

        for rep_idx in range(n_replications):
            seed = T * 2000 + rep_idx
            R_z, R_z_norm = run_single_replication(T, seed)
            raw_regrets.append(R_z)
            norm_regrets.append(R_z_norm)

        raw_mean, raw_p25, raw_p75 = aggregate_replications(raw_regrets)
        norm_mean, norm_p25, norm_p75 = aggregate_replications(norm_regrets)
        lb = analytical_lower_bound(T, SIGMA_W)

        records.append({
            'T': T,
            'raw_mean': raw_mean,
            'raw_p25': raw_p25,
            'raw_p75': raw_p75,
            'norm_mean': norm_mean,
            'norm_p25': norm_p25,
            'norm_p75': norm_p75,
            'lower_bound': lb,
        })

        print(
            f"T={T:5d}  "
            f"R_z: {raw_mean:.2f} [{raw_p25:.2f}, {raw_p75:.2f}]  "
            f"R_z/T: {norm_mean:.4f} [{norm_p25:.4f}, {norm_p75:.4f}]  "
            f"LB: {lb:.2f}"
        )

    df = pd.DataFrame(records)

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    csv_path = os.path.join(results_dir, 'exp3_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_exp3(df, results_dir)

    return df


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_exp3(df: pd.DataFrame, results_dir: str) -> None:
    """Produce and save both exp_3 figures."""
    sns.set_style('whitegrid')
    T_vals = df['T'].to_numpy()
    lb_vals = df['lower_bound'].to_numpy()

    # --- Raw regret + analytical lower bound --------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        T_vals, df['raw_mean'],
        color='steelblue', linewidth=2, label='Mean $R_z(T)$',
    )
    ax.fill_between(
        T_vals, df['raw_p25'], df['raw_p75'],
        color='steelblue', alpha=0.3, label='IQR (25–75%)',
    )
    ax.plot(
        T_vals, lb_vals,
        color='firebrick', linewidth=1.5, linestyle='--',
        label='Analytical lower bound',
    )
    ax.set_title('Exp 3 – Zero-Estimator Regret vs Horizon (Impossibility)')
    ax.set_xlabel('Horizon $T$')
    ax.set_ylabel('Regret $R_z(T)$')
    ax.legend()
    fig.tight_layout()
    raw_path = os.path.join(results_dir, 'exp3_raw_regret.png')
    fig.savefig(raw_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to {raw_path}")

    # --- Normalised regret + lower_bound/T ----------------------------------
    lb_norm_vals = lb_vals / T_vals   # approaches 6*sigma_w as T → ∞

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        T_vals, df['norm_mean'],
        color='steelblue', linewidth=2, label=r'Mean $R_z(T)\,/\,T$',
    )
    ax.fill_between(
        T_vals, df['norm_p25'], df['norm_p75'],
        color='steelblue', alpha=0.3, label='IQR (25–75%)',
    )
    ax.plot(
        T_vals, lb_norm_vals,
        color='firebrick', linewidth=1.5, linestyle='--',
        label=r'Lower bound / $T$  ($\to 6\sigma_w$)',
    )
    ax.set_title(r'Exp 3 – Normalised Regret $R_z(T)\,/\,T$ vs Horizon')
    ax.set_xlabel('Horizon $T$')
    ax.set_ylabel(r'$R_z(T)\,/\,T$')
    ax.legend()
    fig.tight_layout()
    norm_path = os.path.join(results_dir, 'exp3_norm_regret.png')
    fig.savefig(norm_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to {norm_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    results_path = os.path.join(os.path.dirname(__file__), '..', 'results')
    print("=" * 60)
    print("Experiment 3: State-Estimation Impossibility")
    print("=" * 60)
    df = run_exp3(
        T_list=[50, 100, 200, 500, 1000, 2000, 3000],
        n_replications=50,
        results_dir=results_path,
    )
    print("\nSummary:")
    print(df.to_string(index=False))
