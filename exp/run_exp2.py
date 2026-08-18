"""
Experiment 2: Online State Estimation with Random Informative Queries.

Sweeps T in T_list, runs Algorithm 2 against a Kalman predictor benchmark,
and reports raw and sqrt-normalised regret over 50 Monte Carlo replications.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.simulation import make_boeing_system, compute_stabilizing_gain, simulate_boeing_closed_loop
from src.kalman import run_kalman_predictor
from src.algorithm2 import run_algorithm2, generate_query_schedule, compute_state_filter_radius
from src.utils import compute_regret, compute_normalized_regret, aggregate_replications, compute_spectral_radius

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

T_LIST = [100, 200, 500, 1000, 2000, 3000]
N_REPLICATIONS = 50
N_STATE = 4
N_OUTPUT = 3
NOISE_SCALE = 0.0025


def eta_func(j):
    """Learning rate: 0 for first query, 1/j thereafter."""
    return 0.0 if j == 0 else 1.0 / j


def run_exp2():
    # ------------------------------------------------------------------ setup
    A, B, C = make_boeing_system()
    K, A_cl = compute_stabilizing_gain(A, B, C)
    rho = compute_spectral_radius(A_cl)

    print("=" * 60)
    print("Experiment 2: Online State Estimation — Random Queries")
    print("=" * 60)
    print(f"K =\n{K}")
    print(f"rho(A_cl) = {rho:.8f}")
    assert rho < 1.0, f"Closed-loop spectral radius {rho:.6f} >= 1.0 — system not stable"
    print()

    W = NOISE_SCALE * np.eye(N_STATE)
    V = NOISE_SCALE * np.eye(N_OUTPUT)

    rows = []

    # ----------------------------------------------------------------- main loop
    for T in T_LIST:
        h = max(1, int(np.log(T)))           # look-back window (floor of ln T)
        tau = max(int(np.sqrt(T)), h)        # query interval (floor sqrt T, at least h)
        proj_radius = compute_state_filter_radius(h, n=N_STATE, p=N_OUTPUT, large_radius=1000.0)

        print(f"T={T:>5d}  h={h}  tau={tau}  proj_radius={proj_radius:.4f}")

        R_z_vals, R_z_norm_vals, Q_vals = [], [], []

        for rep in range(N_REPLICATIONS):
            seed = T * 3000 + rep

            sim = simulate_boeing_closed_loop(T, A_cl, C, W, V, seed=seed)
            kf = run_kalman_predictor(A_cl, C, W, V, sim['y'])

            query_times = generate_query_schedule(T, tau, seed=seed + 500_000)
            alg = run_algorithm2(
                sim['y'], sim['x'], query_times,
                h, n=N_STATE, eta_func=eta_func, proj_radius=proj_radius,
            )

            # Benchmark losses: ||x_t - x̂_t^KF||^2  for t = 0 … T-1
            kf_losses = np.sum((sim['x'][0:T] - kf['x_hat']) ** 2, axis=1)

            R_z = compute_regret(alg['losses'], kf_losses)
            R_z_norm = compute_normalized_regret(R_z, T, 'sqrt')

            R_z_vals.append(R_z)
            R_z_norm_vals.append(R_z_norm)
            Q_vals.append(len(query_times))

        raw_mean, raw_p25, raw_p75 = aggregate_replications(R_z_vals)
        norm_mean, norm_p25, norm_p75 = aggregate_replications(R_z_norm_vals)
        q_mean, _, _ = aggregate_replications(Q_vals)

        print(
            f"  R_z       mean={raw_mean:9.3f}  p25={raw_p25:9.3f}  p75={raw_p75:9.3f}"
        )
        print(
            f"  R_z/√T    mean={norm_mean:9.4f}  p25={norm_p25:9.4f}  p75={norm_p75:9.4f}"
        )
        print(f"  Queries   mean={q_mean:.1f}")

        rows.append({
            'T': T,
            'tau': tau,
            'raw_mean': raw_mean,
            'raw_p25': raw_p25,
            'raw_p75': raw_p75,
            'norm_mean': norm_mean,
            'norm_p25': norm_p25,
            'norm_p75': norm_p75,
            'queries_mean': q_mean,
        })

    # --------------------------------------------------------------- save CSV
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, 'exp2_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved  → {csv_path}")

    # --------------------------------------------------------------- plots
    _plot_raw_regret(df)
    _plot_norm_regret(df)

    return df


def _plot_raw_regret(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df['T'], df['raw_mean'], marker='o', color='steelblue', linewidth=2, label='Mean $R_z(T)$')
    ax.fill_between(
        df['T'], df['raw_p25'], df['raw_p75'],
        alpha=0.25, color='steelblue', label='IQR [25th–75th]',
    )
    ax.set_xlabel('Horizon $T$', fontsize=13)
    ax.set_ylabel('Raw Regret $R_z(T)$', fontsize=13)
    ax.set_title('Exp 2: Online State Estimation — Raw Regret vs $T$', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    path = os.path.join(RESULTS_DIR, 'exp2_raw_regret.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved     → {path}")


def _plot_norm_regret(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df['T'], df['norm_mean'], marker='o', color='darkorange', linewidth=2,
            label=r'Mean $R_z(T)/\sqrt{T}$')
    ax.fill_between(
        df['T'], df['norm_p25'], df['norm_p75'],
        alpha=0.25, color='darkorange', label='IQR [25th–75th]',
    )
    ax.set_xlabel('Horizon $T$', fontsize=13)
    ax.set_ylabel(r'Normalized Regret $R_z(T)/\sqrt{T}$', fontsize=13)
    ax.set_title(r'Exp 2: Online State Estimation — Normalized Regret vs $T$', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    path = os.path.join(RESULTS_DIR, 'exp2_norm_regret.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved     → {path}")


if __name__ == '__main__':
    run_exp2()
