# The Curious CartPole - Mastering Balance with Q-Learning

Deep Q-Network (DQN) on OpenAI Gymnasium `CartPole-v1`, complete with all five professor-required stages, 20 controlled experiments, interactive Streamlit dashboard with live real-time Gymnasium simulation, automated `pytest` test suite, and academic PDF report.

Computational Cognitive Science, Fall 2026 - Prof. Alaa E. Abdel-Hakim  
Student: Samaan Melad - Faculty of Computers and Artificial Intelligence, Sphinx University

## Overview

A complete, modular PyTorch DQN implementation for `CartPole-v1` covering every requirement in `DRL_Project_Fall2026.docx`:

- **Stage 1 (`cartpole_dqn/environment.py`, `scripts/run_stage1.py`):** Environment initialization & parameter inspection, seeded random-agent baseline, reward histogram, 4-variable state bounds vs. termination threshold analysis, and rendered environment dynamics demonstration.
- **Stage 2 (`cartpole_dqn/replay_buffer.py`, `cartpole_dqn/network.py`, `cartpole_dqn/training.py`):** Multi-capacity circular `ReplayBuffer`, configurable `DQN` MLP, epsilon-greedy exploration (`epsilon=1` random / `epsilon=0` greedy), standalone `train_episode` basic loop, and explicit `terminated` vs. `truncated` handling.
- **Stage 3 (`cartpole_dqn/training.py`, `train.py`):** Bellman updates with frozen target network stabilization, Adam optimizer, MSE loss, gradient-norm clipping (`1.0`), strictly disjoint train/validation/test seed splits enforced by `assert_disjoint_seeds()`, best-validation model selection, structured Python logging + progress bars, and deterministic RNG checkpointing.
- **Stage 4 (`cartpole_dqn/utils.py`, `evaluate.py`, `scripts/generate_gif.py`):** Learning curves, epsilon-decay curve, greedy policy & Q-value landscapes with quantitative overestimation diagnostic, architecture-aware `save_model`/`load_model` with verified prediction consistency, and a verified 500-step animated GIF.
- **Stage 5 (`scripts/run_experiments.py`, `report.pdf`):** All five controlled experiments (3×3 learning-rate × hidden-dimension sweep, 3-point replay buffer capacity sweep, 500-episode Shallow/Deep/Wide architecture comparison, controlled 600-episode target-update ablation, and controlled 400-episode Exploration vs. Exploitation epsilon-decay study) plus all five cognitive science connections (Explanation, DQN relation, Biological analogy, and Limitations).
- **Interactive Dark-Theme Dashboard & Real-Time Live Simulation (`dashboard.py`, `cartpole_dqn/dashboard_ui.py`, `cartpole_dqn/simulation.py`):** Modern dark AI/ML dashboard with 8 pages (Overview, Environment, Training, Model Evaluation, Live Simulation, Experiment Comparison, Model Information, Documentation) reading verified project logs and checkpoints, featuring a flicker-free real-time `CartPole-v1` simulation driven live by `results/cartpole_dqn.pth` (`epsilon = 0.0`) with Start/Pause/Resume/Reset/Next Episode controls, real Gymnasium RGB frame streaming, live Q-values, and live state trajectories.

Every number in `report.pdf`, `cartpole_dqn_project.ipynb`, and `dashboard.py` is read programmatically from genuine raw logs in `results/jobs/` and `results/training_log.json`.

## Headline Results

| Quantity | Verified Measured Value |
|---|---|
| Final unseen evaluation (`seeds 12345..12444`) | **500.0 ± 0.0** over 100 greedy episodes (**100/100 = 100.0%** at the 500-step cap) |
| Seeded random baseline (`seed=1000`, 100 episodes) | **20.7 ± 10.9** (min 9, median 17.5, max 63; **24.1×** improvement) |
| Held-out validation (`seeds 50000..50004`) | **500.0** reached at episode 300 (selected best-validation checkpoint) |
| Main training run (`train.py` / `main.json`) | 600 episodes, 122,402 environment steps, 248.2 s standalone (327.8 s parallel sweep, 1 CPU thread) |
| Recorded demonstration GIF (`seed=7`) | **500 episode steps** encoded as **314 stored GIF frames** (15.4 s playback; verified via `inspect_gif()`) |
| Exp 1 — 3×3 Hyperparameter sweep (200 eps) | Best: `lr=0.001, hidden=256` → **412.5 ± 64.3** (best val 460.6) |
| Exp 2 — Replay buffer sweep (400 eps) | `1,000`: **498.9** (99/100), `10,000`: **500.0** (100/100), `50,000`: **500.0** (100/100) |
| Exp 3 — Architecture comparison (500 eps) | `Shallow` (17,410 params): **500.0**, `Deep` (42,562): **500.0**, `Wide` (3,586): **424.3** (0/100) |
| Exp 4 — Target-update ablation (600 eps) | `every 10 eps`: **215.5 ± 19.0** (0/100) vs. `every 1 ep`: **500.0 ± 0.0** (100/100) |
| Exp 5 — Exploration vs. Exploitation (400 eps) | `decay=30` (fast): late collapse to val **16.2** (eval 500.0 via best-val); `decay=200` (balanced): **500.0 ± 0.0** (100/100, final val 307.0); `decay=800` (slow, ε=0.611): **359.8 ± 163.1** (57/100) |

## Execution Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run Stage 1 (environment inspection, random baseline, histogram & dynamics plots)
python scripts/run_stage1.py

# 3. Run the complete automated test suite (Stages 1-5 + Dashboard & Live Simulation)
pytest -v

# 4. Train the 600-episode DQN (selects best-validation checkpoint; guards superior existing checkpoints)
python train.py

# 5. Evaluate the trained model on 100 unseen test seeds + Q-value overestimation diagnostic
python evaluate.py

# 6. Check status or run/resume all 20 controlled Stage 5 experiments
python scripts/run_experiments.py --status all
python scripts/run_experiments.py

# 7. Generate and verify the trained agent demonstration GIF
python scripts/generate_gif.py

# 8. Launch the dark-theme 8-page Streamlit dashboard & live CartPole simulation
python -m streamlit run dashboard.py --server.port 8501

# (Optional) Launch on a fresh port if another project is already using port 8501
python -m streamlit run dashboard.py --server.port 8510

# 9. Re-execute the complete 5-stage Jupyter notebook from a clean kernel
python -m nbconvert --to notebook --execute --inplace cartpole_dqn_project.ipynb

# 10. Rebuild report.pdf programmatically from raw JSON logs, model, GIF, and plots
python scripts/build_report.py
```

### Checkpoint, Safety Guard & Seed Split Guarantees

- **Strict Seed Separation:** Training episodes use `[seed, seed + episodes)` (`42..641`), held-out validation uses `DEFAULT_VAL_SEEDS = (50000, 50001, 50002, 50003, 50004)`, and final unseen test evaluation uses `DEFAULT_EVAL_SEED = 12345` (`12345..12444`). `assert_disjoint_seeds()` raises `ValueError` on any overlap.
- **Best-Validation Model Selection:** `DQNTrainer` tracks both best-validation weights and final-episode weights, saving both inside `results/cartpole_dqn.pth` and selecting best-validation weights via `use_best_network()`.
- **Superior-Checkpoint Safety Guard:** Running short experiments such as `python train.py --episodes 20` will **not** overwrite a higher-scoring `results/cartpole_dqn.pth` (redirects automatically to `_ep20` unless `--force-overwrite` is explicitly passed).
- **Independent Real-Time Simulation:** Starting the Live Simulation inside `dashboard.py` loads `results/cartpole_dqn.pth` directly without retraining and steps a live Gymnasium `CartPole-v1` environment (`render_mode="rgb_array"`) with greedy DQN actions (`epsilon = 0.0`).

## File Map

| Path | Contents |
|---|---|
| `cartpole_dqn/logging_utils.py` | Structured Python logging and `tqdm` progress bar wrapper |
| `cartpole_dqn/environment.py` | Stage 1 inspection, seeded random baseline, state stats, histogram & dynamics plots |
| `cartpole_dqn/replay_buffer.py` | `ReplayBuffer`: fixed-capacity circular transition memory |
| `cartpole_dqn/network.py` | `DQN` (128-128), `DeepDQN` (256-128-64), `WideDQN` (512), `build_network`, `infer_network_metadata` |
| `cartpole_dqn/training.py` | `train_batch`, `train_episode`, `DQNTrainer`, `train_dqn`, `validate_agent`, `evaluate_agent`, `assert_disjoint_seeds` |
| `cartpole_dqn/utils.py` | Architecture-aware `save_model`/`load_model`, `compute_q_value_diagnostics`, all Stage 4 & 5 plots, GIF recorder |
| `cartpole_dqn/simulation.py` | `LiveCartPoleSimulation` & `encode_frame_jpeg_b64`: thread-safe real-time Gymnasium + trained DQN controller |
| `cartpole_dqn/dashboard_data.py` | Real artifact/JSON loader and cognitive science reference data for the dashboard |
| `cartpole_dqn/dashboard_ui.py` | Dark-theme design system, Plotly dark styling, KPI grids, inline SVG trajectory plot, and live HUD |
| `dashboard.py` | Redesigned 8-page dark-theme Streamlit dashboard & real-time CartPole simulation console |
| `.streamlit/config.toml` | Dark theme and telemetry configuration for Streamlit |
| `train.py` | CLI training entry point with structured logging, progress bar, best-val selection, and safety guard |
| `evaluate.py` | Standalone CLI model evaluator + Q-value overestimation diagnostic |
| `cartpole_dqn_project.ipynb` | Executed 5-stage Jupyter notebook (supports both `RETRAIN = False` and `RETRAIN = True`) |
| `scripts/run_stage1.py` | Standalone Stage 1 CLI runner |
| `scripts/run_experiments.py` | Resumable, RNG-deterministic driver for all 20 controlled experiment jobs |
| `scripts/generate_gif.py` | Standalone trained-agent GIF recording & verification script |
| `scripts/export_artifacts.py` | Rebuilds all plots, GIF, evaluation, and `training_log.json` |
| `scripts/build_notebook.py` | Rebuilds `cartpole_dqn_project.ipynb` source |
| `scripts/build_report.py` | Rebuilds `report.pdf` directly from raw JSON logs, model, GIF, and plots |
| `tests/` | Automated `pytest` suite covering Stages 1–5, logging, Dashboard, and Live Simulation |
| `REQUIREMENTS_CHECKLIST.md` | Complete verified checklist mapping every professor requirement to code, notebook cell, and test results |
| `report.pdf` | Final academic PDF report following the professor's exact 6-section specification |
| `results/` | Trained checkpoint (`cartpole_dqn.pth`), `training_log.json`, 20 experiment JSONs (`jobs/`), plots (`plots/`), GIF (`videos/`) |
