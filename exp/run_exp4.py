"""
Experiment 4: Query-Budget vs Regret Trade-off Study.

For each T in {500, 1000, 2000}, sweeps a range of candidate query intervals tau
and measures how the regret of Algorithm 2 changes with the number of queries.
50 Monte Carlo replications per (T, tau) pair.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.simulation import make_boeing_system, compute_stabilizing_gain, simulate_boeing_closed_loop
from src.kalman import run_kalman_predictor
from src.algorithm2 import run_algorithm2, generate_query_schedule, compute_state_filter_radius
from src.utils import compute_regret, compute_normalized_regret, aggregate_replications, compute_spectral_radius

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

T_LIST = [500, 1000, 2000]
N_REPLICATIONS = 50
N_STATE = 4
N_OUTPUT = 3
NOISE_SCALE = 0.0025

# Visual palette — one colour per T value
T_COLORS = {500: 'steelblue', 1000: 'darkorange', 2000: 'forestgreen'}


def eta_func(j):
    """Learning rate: 0 for first query, 1/j thereafter."""
    return 0.0 if j == 0 else 1.0 / j


def _build_tau_list(T, h):
    """
    Return sorted, de-duplicated tau candidates for a given (T, h).

    Candidates: h, 2h, 5h, floor(T^0.25), floor(sqrt(T)), floor(T^0.75)
    Filtering rules:
      1. tau >= h
      2. floor(T / tau) >= 1  (at least one query block fits)
    Removed values are printed for documentation.
    """
    raw = [
        h,
        2 * h,
        5 * h,
        max(1, int(T ** 0.25)),
        max(1, int(np.sqrt(T))),
        max(1, int(T ** 0.75)),
    ]
    unique_sorted = sorted(set(raw))

    kept, removed = [], []
    for tau in unique_sorted:
        if tau < h:
            removed.append((tau, f'< h={h}'))
        elif T // tau < 1:
            removed.append((tau, f'floor(T/tau)=0'))
        else:
            kept.append(tau)

    if removed:
        desc = ', '.join(f'{v} ({r})' for v, r in removed)
        print(f'    [tau filter] T={T}: removed [{desc}]')

    return kept


def run_exp4():
    # ------------------------------------------------------------------ setup
    A, B, C = make_boeing_system()
    K, A_cl = compute_stabilizing_gain(A, B, C)
    rho = compute_spectral_radius(A_cl)

    print("=" * 60)
    print("Experiment 4: Query-Budget vs Regret Trade-off")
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
        h = max(1, int(np.log(T)))
        proj_radius = compute_state_filter_radius(h, n=N_STATE, p=N_OUTPUT, large_radius=1000.0)
        default_tau = max(1, int(np.sqrt(T)))

        tau_list = _build_tau_list(T, h)

        print(f"T={T:>5d}  h={h}  default_tau={default_tau}  proj_radius={proj_radius:.4f}")
        print(f"  tau candidates: {tau_list}")

        for tau_idx, tau in enumerate(tau_list):
            is_default = (tau == default_tau)

            R_z_vals, R_z_norm_vals, Q_vals = [], [], []

            for rep in range(N_REPLICATIONS):
                seed = T * 4000 + tau_idx * 100 + rep

                sim = simulate_boeing_closed_loop(T, A_cl, C, W, V, seed=seed)
                kf = run_kalman_predictor(A_cl, C, W, V, sim['y'])

                query_times = generate_query_schedule(T, tau, seed=seed + 700_000)
                alg = run_algorithm2(
                    sim['y'], sim['x'], query_times,
                    h, n=N_STATE, eta_func=eta_func, proj_radius=proj_radius,
                )

                # Benchmark losses: ||x_t - x̂_t^KF||^2  for t = 0 … T-1
                kf_losses = np.sum((sim['x'][0:T] - kf['x_hat']) ** 2, axis=1)

                R_z = compute_regret(alg['losses'], kf_losses)
                R_z_norm_sqrt = compute_normalized_regret(R_z, T, 'sqrt')
                Q = len(query_times)

                R_z_vals.append(R_z)
                R_z_norm_vals.append(R_z_norm_sqrt)
                Q_vals.append(Q)

            raw_mean, raw_p25, raw_p75 = aggregate_replications(R_z_vals)
            norm_mean, norm_p25, norm_p75 = aggregate_replications(R_z_norm_vals)
            q_mean, _, _ = aggregate_replications(Q_vals)

            tag = ' [DEFAULT]' if is_default else ''
            print(
                f"  tau={tau:>5d}{tag:<10s}  Q={q_mean:6.1f}  "
                f"R_z={raw_mean:9.3f}  R_z/√T={norm_mean:.4f}"
            )

            rows.append({
                'T': T,
                'tau': tau,
                'Q_mean': q_mean,
                'raw_mean': raw_mean,
                'raw_p25': raw_p25,
                'raw_p75': raw_p75,
                'norm_mean': norm_mean,
                'norm_p25': norm_p25,
                'norm_p75': norm_p75,
            })

        print()

    # --------------------------------------------------------------- save CSV
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, 'exp4_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"Results saved  → {csv_path}")

    # --------------------------------------------------------------- plots
    _plot_regret_vs_tau(df)
    _plot_regret_vs_queries(df)
    _plot_norm_regret_vs_tau(df)

    return df


# ---------------------------------------------------------------------- plots

def _default_tau(T):
    return max(1, int(np.sqrt(T)))


def _add_default_marker(ax, sub_df, T, x_col, y_col):
    """Overlay a gold star at the default-tau data point."""
    dtau = _default_tau(T)
    mask = sub_df['tau'] == dtau
    if mask.any():
        row = sub_df[mask]
        ax.scatter(
            row[x_col], row[y_col],
            marker='*', s=220, color='gold', edgecolors='black',
            linewidths=0.7, zorder=6,
        )


def _star_legend_handle():
    return Line2D(
        [0], [0], marker='*', color='w', markerfacecolor='gold',
        markeredgecolor='black', markeredgewidth=0.7, markersize=14,
        label=r'Default $\tau = \lfloor\sqrt{T}\rfloor$',
    )


def _plot_regret_vs_tau(df):
    fig, ax = plt.subplots(figsize=(9, 5))

    for T in T_LIST:
        sub = df[df['T'] == T].sort_values('tau')
        c = T_COLORS[T]
        ax.plot(sub['tau'], sub['raw_mean'], marker='o', color=c, linewidth=2, label=f'$T={T}$')
        ax.fill_between(sub['tau'], sub['raw_p25'], sub['raw_p75'], alpha=0.2, color=c)
        _add_default_marker(ax, sub, T, 'tau', 'raw_mean')

    ax.set_xscale('log')
    ax.set_xlabel(r'Query interval $\tau$', fontsize=13)
    ax.set_ylabel(r'Raw Regret $R_z(T)$', fontsize=13)
    ax.set_title('Exp 4: Regret vs Query Interval $\\tau$', fontsize=13)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(_star_legend_handle())
    ax.legend(handles=handles, fontsize=11)
    ax.grid(True, alpha=0.3, which='both')

    path = os.path.join(RESULTS_DIR, 'exp4_regret_vs_tau.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved     → {path}")


def _plot_regret_vs_queries(df):
    fig, ax = plt.subplots(figsize=(9, 5))

    for T in T_LIST:
        # Sort ascending by query count so the line runs left-to-right
        sub = df[df['T'] == T].sort_values('Q_mean')
        c = T_COLORS[T]
        ax.plot(sub['Q_mean'], sub['raw_mean'], marker='o', color=c, linewidth=2, label=f'$T={T}$')
        ax.fill_between(sub['Q_mean'], sub['raw_p25'], sub['raw_p75'], alpha=0.2, color=c)
        _add_default_marker(ax, sub, T, 'Q_mean', 'raw_mean')

    ax.set_xlabel('Mean Query Count $Q$', fontsize=13)
    ax.set_ylabel(r'Raw Regret $R_z(T)$', fontsize=13)
    ax.set_title('Exp 4: Regret vs Query Count', fontsize=13)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(_star_legend_handle())
    ax.legend(handles=handles, fontsize=11)
    ax.grid(True, alpha=0.3)

    path = os.path.join(RESULTS_DIR, 'exp4_regret_vs_queries.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved     → {path}")


def _plot_norm_regret_vs_tau(df):
    fig, ax = plt.subplots(figsize=(9, 5))

    for T in T_LIST:
        sub = df[df['T'] == T].sort_values('tau')
        c = T_COLORS[T]
        ax.plot(sub['tau'], sub['norm_mean'], marker='o', color=c, linewidth=2, label=f'$T={T}$')
        ax.fill_between(sub['tau'], sub['norm_p25'], sub['norm_p75'], alpha=0.2, color=c)
        _add_default_marker(ax, sub, T, 'tau', 'norm_mean')

    ax.set_xscale('log')
    ax.set_xlabel(r'Query interval $\tau$', fontsize=13)
    ax.set_ylabel(r'Normalized Regret $R_z(T)/\sqrt{T}$', fontsize=13)
    ax.set_title(r'Exp 4: Normalized Regret vs Query Interval $\tau$', fontsize=13)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(_star_legend_handle())
    ax.legend(handles=handles, fontsize=11)
    ax.grid(True, alpha=0.3, which='both')

    path = os.path.join(RESULTS_DIR, 'exp4_norm_regret_vs_tau.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved     → {path}")


if __name__ == '__main__':
    run_exp4()
