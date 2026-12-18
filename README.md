# The Curious CartPole — Mastering Balance with Deep Q-Networks

**Course:** Computational Cognitive Science — Fall 2026  
**Instructor:** Prof. Alaa E. Abdel-Hakim  
**University:** Sphinx University — Faculty of Computers and Artificial Intelligence  
**Repository:** https://github.com/samaanmelad123-ops/cartpole-dqn

### Project Team / إعداد الطلاب

1. جورج أمجد أنور
2. سمعان ميلاد أمين
3. فادي يوحنا شفيق
4. محمود عمرو محمود
5. يوستينا باسم مكين
6. تغريد حسن محمد
7. يوليانه علاء عزت
8. رولا نياظ فؤاد

---

## Project Overview

This project implements a modular PyTorch Deep Q-Network (DQN) to solve OpenAI Gymnasium's `CartPole-v1` benchmark following all five stages of the official assignment (`DRL_Project_Fall2026.docx`):

1. **Stage 1 — Environment Setup & Understanding:** `CartPole-v1` MDP inspection, 5-episode and 100-episode seeded random baselines, reward histogram, empirical state-variable range analysis, and rendered environment dynamics.
2. **Stage 2 — Building the Q-Learning Foundation:** Circular `ReplayBuffer`, `DQN` multi-layer perceptron, epsilon-greedy action selection, and single-episode `train_episode()` loop.
3. **Stage 3 — Complete DQN Implementation:** Bellman optimality update with frozen target network, Adam optimizer, MSE loss, global gradient clipping (`max_norm = 1.0`), exponential epsilon decay, disjoint train/validation/test seed splits, and best-validation checkpoint selection.
4. **Stage 4 — Visualization & Analysis:** Learning curves, epsilon-decay curve, required 20×20 greedy policy grid (`[-2.4, 2.4] × [-0.2, 0.2]`), detailed 60×60 policy and Q-value landscapes, Q-value overestimation diagnostic, architecture-aware `save_model()` / `load_model()`, and verified animated GIF demonstration.
5. **Stage 5 — Experimentation & Cognitive Science Connections:** Full 27-configuration (`3 × 3 × 3`) hyperparameter grid (`learning_rate × hidden_dim × buffer_capacity`), 500-episode architecture comparison (`Shallow` vs. `Deep` vs. `Wide`), supplementary 400-episode buffer-capacity and 600-episode target-update ablations, controlled exploration-decay comparison, and five biological/cognitive parallels.

---

## CartPole-v1 Environment

| Component | Specification |
|---|---|
| **State space** (`Box(4,)`) | Cart position `x` (`|x| > 2.4` terminates; obs box `±4.8`), cart velocity `x_dot` (`±inf`), pole angle `theta` (`|theta| > 0.2095 rad` / `±12°` terminates; obs box `±24°`), pole angular velocity `theta_dot` (`±inf`). |
| **Action space** (`Discrete(2)`) | `0` = push cart left, `1` = push cart right. |
| **Reward & horizon** | `+1.0` per surviving step up to Gymnasium's **500-step episode cap** (`truncated = True` at step 500). Reaching 500 means sustaining balance for the maximum allowed episode duration; the assignment's solved threshold is `195` (Gymnasium v1 criterion: `475`). |
| **Discount factor** | `gamma = 0.99`. |

---

## DQN Architecture

The default `DQN` (`Shallow`, 17,410 trainable parameters) is a two-hidden-layer MLP mapping the 4D continuous state to two unbounded linear action values `[Q(s, left), Q(s, right)]`:

```text
Input (4) -> Linear(4, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 2)
```

Two additional architectures are included in `cartpole_dqn/network.py` for Stage 5 comparison:
- **`Deep` (`DeepDQN`, 42,562 params):** `4 -> 256 -> 128 -> 64 -> 2` (ReLU hidden layers)
- **`Wide` (`WideDQN`, 3,586 params):** `4 -> 512 -> 2` (single ReLU hidden layer)

### Main Features

- **Experience Replay (`ReplayBuffer`):** Fixed-capacity circular memory storing `(state, action, reward, next_state, done)` transitions and sampling uniform random mini-batches (`batch_size = 64`).
- **Frozen Target Network & Bellman Update:** Computes `y = r + gamma * (1 - d) * max_a' Q_target(s', a')` under `torch.no_grad()` with `done = terminated or truncated` by default (optional `bootstrap_on_truncation` flag retained for experimentation).
- **Strict Train / Validation / Test Seed Separation:** Training seeds `[seed, seed + episodes)`, held-out validation seeds `(50000..50004)`, and unseen final test seeds `(12345..12444)`, runtime-checked by `assert_disjoint_seeds()`.
- **Best-Validation Selection & Safety Guard:** Tracks both best-validation and final-episode weights; `train.py` prevents short smoke runs from overwriting a superior `results/cartpole_dqn.pth`.
- **Interactive Streamlit Dashboard (`dashboard.py`):** Optional 8-page dark-theme console with real-time Gymnasium `CartPole-v1` inference driven by the saved DQN checkpoint (`epsilon = 0.0`).

---

## Project Structure

```text
cartpole_dqn_project_FINAL_SUBMISSION/
├── cartpole_dqn/
│   ├── __init__.py          # Public package exports
│   ├── replay_buffer.py     # Circular Experience Replay memory
│   ├── network.py           # DQN, DeepDQN, WideDQN, metadata introspection
│   ├── training.py          # Bellman update, DQNTrainer, validation, evaluation
│   ├── utils.py             # Seeding, save/load, plotting, Q diagnostics, GIF recording
│   ├── environment.py       # Stage 1 inspection, random baseline, dynamics visuals
│   ├── logging_utils.py     # Structured logging and tqdm progress bars
│   ├── simulation.py        # Real-time Gymnasium + trained DQN controller
│   ├── dashboard_data.py    # Artifact loaders for the dashboard
│   └── dashboard_ui.py      # Streamlit UI components
├── scripts/
│   ├── run_stage1.py        # Stage 1 CLI baseline & environment visuals
│   ├── run_grid27.py        # Complete 27-configuration (3x3x3) hyperparameter grid
│   ├── run_experiments.py   # Resumable runner for main, architecture, buffer, TUF, decay runs
│   ├── export_artifacts.py  # Rebuilds plots, GIF, and training_log.json
│   ├── generate_gif.py      # Records and verifies the greedy episode GIF
│   ├── build_notebook.py    # Generates cartpole_dqn_project.ipynb
│   └── build_report.py      # Generates report.pdf from verified saved logs & plots
├── tests/
│   ├── test_replay_buffer.py
│   ├── test_network.py
│   ├── test_training.py
│   ├── test_model_io.py
│   ├── test_stage1_environment.py .. test_stage5_experiments.py
│   └── test_dashboard.py
├── results/
│   ├── cartpole_dqn.pth     # Trained main checkpoint (best-validation + final weights)
│   ├── training_log.json    # Main 600-episode training and 100-episode test log
│   ├── jobs.json            # Experiment registry
│   ├── jobs/                # Raw JSON logs for 20 controlled runs
│   ├── grid27/              # Full 27-grid jobs/, summary.json, summary.csv, plots/
│   ├── plots/               # All generated figures (learning curves, 20x20 & 60x60 policy, etc.)
│   └── videos/              # Verified greedy demonstration GIF (cartpole_agent.gif)
├── train.py                 # Main CLI training entry point
├── evaluate.py              # Standalone CLI evaluation + Q-value diagnostic
├── dashboard.py             # Streamlit interactive dashboard & live simulation
├── cartpole_dqn_project.ipynb
├── report.pdf
├── requirements.txt
├── pytest.ini
└── .gitignore
```

---

## Installation (Windows PowerShell)

Navigate to your local project directory (for example `F:\cartpole_dqn_project_FINAL_SUBMISSION` or `D:\cartpole_dqn_project_FINAL_SUBMISSION`) and create a Python 3.10+ virtual environment:

```powershell
cd F:\cartpole_dqn_project_FINAL_SUBMISSION
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

*(If Python 3.11 is installed instead of 3.10, use `py -3.11 -m venv .venv` or `python -m venv .venv`.)*

### Installing PyTorch and Project Dependencies

If you have the local CUDA wheel (`torch-2.5.1+cu121-cp310-cp310-win_amd64.whl` for 64-bit Windows + Python 3.10) in the project folder or in `D:\CartPole`, install it directly before `requirements.txt` (do not commit `.whl` files to Git; `*.whl` is ignored by `.gitignore`):

```powershell
# Option A: wheel in the current project folder
python -m pip install ".\torch-2.5.1+cu121-cp310-cp310-win_amd64.whl"

# Option B: wheel stored in D:\CartPole
python -m pip install "D:\CartPole\torch-2.5.1+cu121-cp310-cp310-win_amd64.whl"

# Install remaining project dependencies (compatible with PyTorch 2.5.1+cu121 and newer)
python -m pip install -r requirements.txt
```

If no local wheel is present, `python -m pip install -r requirements.txt` installs PyTorch and all required packages automatically.

### Verify PyTorch Installation

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

CUDA availability depends on the installed NVIDIA driver and CUDA-enabled PyTorch build. On the verification machine (Python 3.11.9), this project was verified with `PyTorch 2.15.0+cpu` (`CUDA available: False`).

---

## How to Run

### 1. Train the Main DQN Agent
```powershell
python train.py
# Short smoke test (saved with a separate tag so results/cartpole_dqn.pth is never overwritten)
python train.py --episodes 15 --tag smoke-test
```

### 2. Evaluate or Load the Trained Model
```powershell
python evaluate.py
```
Or load directly in Python:
```python
from cartpole_dqn import load_model, evaluate_agent
q_net, ckpt = load_model("results/cartpole_dqn.pth")
res = evaluate_agent(q_net, episodes=100)
```

### 3. Execute the Complete 27-Configuration Hyperparameter Grid
```powershell
python scripts/run_grid27.py --status
python scripts/run_grid27.py
# Optional parallel CPU execution (each worker pinned to 1 PyTorch thread)
python scripts/run_grid27.py --workers 4
```

### 4. Run the Jupyter Notebook
```powershell
python -m nbconvert --to notebook --execute --inplace cartpole_dqn_project.ipynb
```
By default `RETRAIN = False` loads the saved 600-episode main run from `results/` so the full notebook executes cleanly in under a minute.

### 5. Run the Automated Test Suite
```powershell
python -m pytest tests -q
```

### 6. Rebuild Report or Launch Interactive Dashboard
```powershell
python scripts/build_report.py
python -m streamlit run dashboard.py --server.port 8501
```

---

## Where Generated Results Are Stored

- `results/cartpole_dqn.pth` & `results/training_log.json` — Main 600-episode model weights and logs.
- `results/grid27/jobs/` — Individual JSON logs for all 27 `(lr, hidden_dim, buffer_capacity)` runs.
- `results/grid27/summary.json` & `results/grid27/summary.csv` — Consolidated 27-configuration table and validation-selected winner.
- `results/grid27/plots/` — Three per-buffer validation heatmaps (`grid27_heatmap_buffer_{1000,10000,50000}.png`) plus combined overview (`grid27_heatmaps_all.png`).
- `results/jobs/` — Raw JSON logs for the 20 controlled experiment runs (main, target-update ablation, 3×3 sweep, 400-ep buffer sweep, 500-ep architectures, 400-ep epsilon decay).
- `results/plots/` — Stage 1–5 figures including `policy_20x20.png`, `policy.png`, `q_values.png`, `training_curves.png`, `epsilon_decay.png`, and `arch_comparison.png`.
- `results/videos/cartpole_agent.gif` — Verified 500-step greedy demonstration GIF (`seed = 7`, 314 stored frames, 15.4 s playback).

---

## Verified Experimental Results

Every value below is read directly from saved JSON logs in `results/`.

| Experiment | Metric / Finding (Verified from Saved Logs) |
|---|---|
| **Random Baseline** (`seed=1000`, 100 eps) | Mean **20.7 ± 10.9** (min `9`, median `17.5`, max `63`); 5-ep demo (`seed=1`) mean **21.2**. |
| **Main DQN Run** (600 eps, `Shallow 128-128`, `lr=1e-3`, `buffer=10k`, `target_update_freq=1`) | Best held-out validation **500.0** (ep `300`); 100-episode unseen greedy test (`seeds 12345..12444`): **500.0 ± 0.0** (**100/100** at 500-step cap, **24.1×** random baseline). |
| **Full 27-Config Hyperparameter Grid** (200 eps, `3×3×3`, selected strictly by validation) | **27/27 completed** (9 reused from exact matching `buffer=10,000` logs + 18 newly trained). Best by validation (`best_val`, tie-broken by `final_val`): **`lr=0.001, hidden_dim=64, buffer_capacity=50,000`** (`best_val = 500.0`, `final_val = 500.0`, converged ep `63`). Mean `best_val` by `lr`: `1e-3` (**333.9**) > `1e-4` (**305.1**, highest mean `final_val = 283.4`) > `1e-2` (**295.7**, lowest mean `final_val = 100.6` due to instability/collapse). |
| **Architecture Comparison** (500 eps, identical settings) | `Shallow` (17,410 params): best val **500.0**, test **500.0 ± 0.0** (100/100); `Deep` (42,562 params): best val **500.0**, test **500.0 ± 0.0** (100/100); `Wide` (3,586 params, single layer): best val **430.4**, test **424.3 ± 16.1** (0/100). |
| **Target-Update Ablation (Supplementary)** (600 eps) | Assignment example `target_update_freq = 10`: test **215.5 ± 19.0** (0/100) vs. `target_update_freq = 1`: **500.0 ± 0.0** (100/100). |
| **Exploration vs. Exploitation** (400 eps, `epsilon_decay`) | Fast (`30`): late validation collapses to **16.2** (rescued to `500.0` only by best-val selection); Balanced (`200`): **500.0 ± 0.0** (final val **307.0**); Slow (`800`, final `ε = 0.611`): **359.8 ± 163.1** (57/100). |

---

## Limitations

- **Single random seed per grid cell (`seed = 42`):** Ensures exact paired comparisons across hyperparameters, but multi-seed averaging would quantify inter-seed variance.
- **Vanilla DQN Q-value overestimation:** Predicted upright Q-values (`[179.08, 177.35]`) exceed the discounted return ceiling `1 / (1 - 0.99) = 100.0` by `1.79×` due to bootstrapping maximization bias; Double DQN would suppress this bias.
- **200-episode horizon in the 27-grid:** Four short-episode cells accumulate `< 10,000` transitions in 200 episodes, so `buffer = 10,000` and `50,000` behave identically there (complemented by the 400-episode buffer sweep exceeding 50k steps).
- **Episode length ceiling:** Gymnasium `CartPole-v1` truncates episodes at 500 steps; reported 500.0 scores reflect reaching this maximum environment horizon.
