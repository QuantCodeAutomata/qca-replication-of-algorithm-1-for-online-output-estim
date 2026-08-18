# Replication of Online Learning Algorithms for Linear Dynamical Systems

A quantitative replication of online learning algorithms for filtering and prediction
in linear dynamical systems (LDS). This project implements and benchmarks two gradient-based
online algorithms — an output predictor (Algorithm 1) and a state estimator (Algorithm 2) —
against optimal Kalman filter baselines across four controlled experiments.

---

## Background

Linear dynamical systems of the form

```
x_{t+1} = A x_t + w_t
y_t     = C x_t + v_t
```

arise throughout control, signal processing, and time-series analysis. The Kalman filter
is the optimal (minimum-variance) linear estimator when the noise statistics `(W, V)` are
known. This project replicates the regime where model parameters are unknown and an online
learner must compete with the Kalman predictor in hindsight, achieving sublinear regret.

---

## Experiments

### Experiment 1 — Output Prediction on a Random LDS
Applies **Algorithm 1** (online gradient descent on an output-filter parameterised by
matrices `{N_i}_{i=1}^{h}`) to a randomly generated, stable LDS (`n=4`, `p=2`, `ρ(A)=0.9`).
Compares cumulative squared-prediction loss against the Kalman predictor over `T` steps.
Reports normalised regret `R_T / log(T)^4` across multiple random seeds.

### Experiment 2 — Output Prediction on the Boeing Lateral-Dynamics System
Applies **Algorithm 1** to the discretised Boeing 747 lateral-dynamics model (4-state,
2-input, 3-output). The plant is stabilised by a pre-computed linear state-feedback gain `K`,
and Gaussian process/measurement noise is injected. Compares prediction loss and regret
against the Kalman predictor for the closed-loop system.

### Experiment 3 — State Estimation with Partial State Queries
Applies **Algorithm 2** (output filter plus intermittent full-state queries) to a random
LDS. Queries arrive on a random schedule with one query per block of length `τ = ⌊√T⌋`.
Benchmarks cumulative squared state-estimation error against the Kalman state predictor.
Reports normalised regret as a function of `T` and query rate `τ`.

### Experiment 4 — Scalar LDS Parameter Sweep
Sweeps over scalar system parameter `a ∈ (-1, 1)` and noise ratios `σ_w / σ_v` on a
1-dimensional LDS. Tracks how normalised regret of Algorithm 1 scales with system
stability margin `(1 - |a|)` and signal-to-noise ratio, providing intuition for the
theoretical bounds.

---

## Repository Structure

```
project/
├── src/                    # Core library modules
│   ├── __init__.py
│   ├── simulation.py       # LDS simulators (random, Boeing, scalar)
│   ├── kalman.py           # Kalman predictor (output and state)
│   ├── algorithm1.py       # Algorithm 1: online output filter
│   ├── algorithm2.py       # Algorithm 2: online state filter with queries
│   └── utils.py            # Shared utilities (projection, regret, lags)
├── exp/                    # Experiment runner scripts
│   ├── __init__.py
│   ├── exp1_random_lds.py
│   ├── exp2_boeing.py
│   ├── exp3_state_estimation.py
│   └── exp4_scalar_sweep.py
├── tests/                  # pytest test suite
│   ├── __init__.py
│   ├── test_simulation.py
│   ├── test_kalman.py
│   ├── test_algorithms.py
│   └── test_utils.py
├── results/                # Generated plots and CSV summaries
│   └── RESULTS.md
├── data/                   # Placeholder for any cached data
│   └── .gitkeep
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Requires **Python 3.10+**.

```bash
# 1. Clone the repository
git clone <repo-url>
cd project

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Experiments

Each experiment script is self-contained and writes plots and summary CSVs to `results/`.

```bash
# Experiment 1: Output prediction on a random LDS
python -m exp.exp1_random_lds

# Experiment 2: Output prediction on the Boeing system
python -m exp.exp2_boeing

# Experiment 3: State estimation with partial state queries
python -m exp.exp3_state_estimation

# Experiment 4: Scalar LDS parameter sweep
python -m exp.exp4_scalar_sweep
```

### Common CLI options

All experiment scripts accept optional command-line arguments:

| Flag | Default | Description |
|------|---------|-------------|
| `--T` | `500` | Time horizon |
| `--seeds` | `20` | Number of random replication seeds |
| `--outdir` | `results/` | Directory for output files |

Example:

```bash
python -m exp.exp1_random_lds --T 1000 --seeds 50 --outdir results/
```

---

## Running the Tests

```bash
# Run the full test suite from the project root
pytest tests/ -v

# Run a single test file
pytest tests/test_simulation.py -v

# Run a specific test
pytest tests/test_kalman.py::test_kalman_predictor_no_lookahead -v

# Show coverage (requires pytest-cov)
pytest tests/ --cov=src --cov-report=term-missing
```

All tests should pass before running experiments. Expected output:

```
tests/test_simulation.py   ........   8 passed
tests/test_kalman.py       ....       4 passed
tests/test_algorithms.py   .........  9 passed
tests/test_utils.py        .........  9 passed
```

---

## Expected Outputs

After running all four experiments, `results/` will contain:

| File | Description |
|------|-------------|
| `exp1_losses.png` | Cumulative loss curves: Algorithm 1 vs Kalman (random LDS) |
| `exp1_regret.png` | Normalised regret `R_T / log(T)^4` vs `T` |
| `exp1_summary.csv` | Per-seed regret statistics |
| `exp2_losses.png` | Cumulative loss curves: Algorithm 1 vs Kalman (Boeing) |
| `exp2_regret.png` | Normalised regret for Boeing system |
| `exp2_summary.csv` | Boeing experiment regret statistics |
| `exp3_losses.png` | Cumulative state-estimation loss curves |
| `exp3_regret.png` | Normalised state-estimation regret vs `T` |
| `exp3_summary.csv` | State-estimation regret statistics |
| `exp4_heatmap.png` | Regret heatmap over `(a, σ_w/σ_v)` grid |
| `exp4_summary.csv` | Scalar sweep summary table |

Key quantitative results to verify against the source paper:

- **Experiment 1**: Normalised regret `R_T / log(T)^4` should remain bounded and decay
  toward zero as `T` grows, confirming sublinear regret of Algorithm 1.
- **Experiment 2**: Algorithm 1 achieves near-Kalman performance on the Boeing system
  without knowledge of `(A, C, W, V)`.
- **Experiment 3**: Algorithm 2 achieves sublinear state-estimation regret with query
  rate `τ = O(√T)`.
- **Experiment 4**: Regret degrades gracefully as `|a| → 1` (near-unstable) and as
  the noise ratio `σ_w/σ_v` increases.

---

## Citation

If you use this replication, please cite the original work:

```
Hazan, E., Lee, H., Singh, K., Zhang, C., & Zhang, Y. (2018).
Spectral Filtering for General Linear Dynamical Systems.
Advances in Neural Information Processing Systems (NeurIPS).
```
