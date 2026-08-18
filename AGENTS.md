# Project: Replication of Online Learning Algorithms for Linear Dynamical Systems

## Purpose
Quantitative replication of online learning / filtering algorithms for linear dynamical
systems (LDS). Competes with the Kalman filter in hindsight, achieving sublinear regret
without knowledge of system parameters (A, C, W, V).

## Repository Layout
```
src/            Core library (simulation, kalman, algorithm1, algorithm2, utils)
exp/            Experiment runner scripts (exp1–exp4)
tests/          pytest suite (test_simulation, test_kalman, test_algorithms, test_utils)
results/        Output plots (PNG) and summary tables (CSV)
data/           Placeholder for cached data
```

## Key Modules (src/)
- `simulation.py`  — `simulate_random_lds`, `make_boeing_system`, `compute_stabilizing_gain`,
                      `simulate_boeing_closed_loop`, `simulate_scalar_lds`
- `kalman.py`      — `run_kalman_predictor`, `run_scalar_kalman_predictor`
- `algorithm1.py`  — `run_algorithm1`, `compute_output_filter_prediction`,
                      `compute_output_filter_gradient`
- `algorithm2.py`  — `run_algorithm2`, `generate_query_schedule`,
                      `compute_state_filter_prediction`
- `utils.py`       — `project_frobenius`, `compute_regret`, `compute_normalized_regret`,
                      `aggregate_replications`, `get_lagged_outputs`,
                      `compute_spectral_radius`, `compute_steady_state_riccati`

## System Conventions
- Random LDS: n=4 states, p=2 outputs, spectral radius rescaled to exactly 0.9.
- x_0 = 0 always (deterministic initial state).
- Boeing system: A(4×4), B(4×2), C(3×4); A[0,0]=0.99, A[1,2]=4.7, C[2,2]=1.0.
- Kalman predictor: hat_x[0] = 0, hat_y[0] = 0 (no past data at t=0).
- Algorithm 1 filter horizon: h = floor(log T).
- Algorithm 2 query rate: tau = floor(sqrt(T)), one random query per block.
- Normalised regret modes: 'log4' → R_T / log(T)^4, 'sqrt' → R_T / sqrt(T).

## Test Suite
Run with: `pytest tests/ -v`
- test_simulation.py  9 tests
- test_kalman.py      5 tests
- test_algorithms.py  11 tests
- test_utils.py       11 tests

## Experiment Runners (exp/)
- `run_exp1.py`  — Online output estimation (Algorithm 1) vs Kalman predictor.
                   Sweeps T ∈ {50,100,200,500,1000,2000,3000}, 50 replications each.
                   h = max(1, floor(ln T));  proj_radius = compute_output_filter_radius(h, p=2).
                   eta_func(t) = 0 if t==0 else 1/(log(T)^4 * t).
                   seed = T*1000 + rep_idx.
                   Kalman benchmark: kf_losses = ||y - y_hat||^2 per timestep (sum over p).
                   Normalised regret: R_y / log(T)^4 via compute_normalized_regret(..., 'log4').
                   Outputs: results/exp1_results.csv, exp1_raw_regret.png, exp1_norm_regret.png.
- `run_exp3.py`  — Impossibility illustration: zero estimator vs Kalman on scalar LDS.
                   Scalar system: x_{t+1}=0.2 x_t + r*w_tilde, y_t=(1/r) x_t + v_t.
                   r ~ Uniform({1,4,-2}) per replication; sigma_w=1.0; sigma_v=1/T.
                   q = r^2 * sigma_w (process-noise variance for Kalman).
                   Zero estimator: hat_x_t = 0 (never uses observations).
                   seed = T*2000 + rep_idx (same seed for rng.choice(r) and simulate_scalar_lds).
                   Analytical lower bound: 6*T*sigma_w - (56+50*sigma_w)/(1875*sigma_w).
                   Normalised: R_z/T.
                   Outputs: results/exp3_results.csv, exp3_raw_regret.png, exp3_norm_regret.png.
- `run_exp2.py`  — Online state estimation (Algorithm 2) vs Kalman benchmark.
                   Sweeps T ∈ {100,200,500,1000,2000,3000}, 50 replications each.
                   h = floor(ln T), tau = max(floor(√T), h).
                   seed = T*3000 + rep (simulation); seed+500000 (query schedule).
                   Outputs: results/exp2_results.csv, exp2_raw_regret.png, exp2_norm_regret.png.
- `run_exp4.py`  — Query-budget vs regret trade-off (Algorithm 2).
                   Sweeps T ∈ {500,1000,2000} × tau candidates, 50 replications each.
                   tau candidates: {h, 2h, 5h, T^0.25, √T, T^0.75} de-duplicated,
                   sorted, filtered to tau ≥ h and floor(T/tau) ≥ 1.
                   seed = T*4000 + tau_idx*100 + rep; seed+700000 (query schedule).
                   Outputs: results/exp4_results.csv, exp4_regret_vs_tau.png,
                            exp4_regret_vs_queries.png, exp4_norm_regret_vs_tau.png.
                   Default tau=floor(√T) point highlighted with a gold star marker.

## Benchmark Loss Computation (exp2, exp4)
kf_state_losses = ||sim['x'][0:T] - kf['x_hat']||^2 per timestep  (shape T,)
sim['x'] has shape (T+1, n); kf['x_hat'] has shape (T, n) (predictor timing).
Regret: R_z = compute_regret(alg['losses'], kf_state_losses).
Normalised: R_z/sqrt(T) via compute_normalized_regret(R_z, T, 'sqrt').

## Implementation Notes
- `project_frobenius` uses `np.sqrt(np.sum(M * M))` (not `np.linalg.norm(M, 'fro')`) to
  support N-D arrays (e.g. shape (h, p, p) used by Algorithm 1 / Algorithm 2).
- `compute_steady_state_riccati` exploits the duality principle:
  `solve_discrete_are(A.T, C.T, W, V)` yields the predictor-form DARE solution.
- `compute_stabilizing_gain` primary path: K = -K_sf @ pinv(C) (negated LQR gain).
  For the Boeing system, `rho(A_cl) ≈ 0.993 < 1` with the primary path (no fallback needed).
- All noise sampling uses `np.random.default_rng(seed)` for reproducibility.
- `run_kalman_predictor` output shapes: x_hat (T,n), y_hat (T,p), gains (T,n,p), Sigmas (T,n,n).

## Dependencies
numpy>=1.26, scipy>=1.14, matplotlib>=3.7, seaborn>=0.13, pandas>=2.2, pytest>=8.0
