"""Build the project notebook (nbformat) and save it next to the package."""

import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "cartpole_dqn_project.ipynb")

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# The Curious CartPole - Mastering Balance with Q-Learning

**Computational Cognitive Science - Fall 2026 - Prof. Alaa E. Abdel-Hakim**  
**Sphinx University — Faculty of Computers and Artificial Intelligence**  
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

This notebook works through all five stages of the official project specification (`DRL_Project_Fall2026.docx`) on Gymnasium `CartPole-v1`:

1. **Stage 1 — Environment Setup & Understanding** (MDP formulation, parameter inspection, 5-episode and 100-episode seeded random baselines, reward histogram, 4-variable range analysis, visual dynamics demonstration)
2. **Stage 2 — Building the Q-Learning Foundation** (multi-capacity circular `ReplayBuffer`, configurable `DQN` MLP, epsilon-greedy exploration tests, basic `train_episode` training loop)
3. **Stage 3 — Complete DQN Implementation** (Bellman update, online/target networks, gradient clipping, Adam + MSE loss, strictly disjoint train/validation/test seed splits, best-validation checkpoint selection)
4. **Stage 4 — Visualization & Analysis** (learning curves, epsilon decay, required 20×20 greedy policy grid plus detailed 60×60 policy & Q-value landscapes with overestimation diagnostic, architecture-aware `save_model`/`load_model` verification, recorded animated GIF)
5. **Stage 5 — Experimentation & Cognitive Science Connections** (complete 27-configuration 3×3×3 hyperparameter grid across `lr × hidden_dim × buffer_capacity`, 500-ep Shallow/Deep/Wide architecture comparison, supplementary 400-ep buffer and 600-ep target-update ablations, controlled fast/balanced/slow Exploration vs. Exploitation analysis, and all five cognitive neuroscience parallels)

All reusable code lives in `cartpole_dqn/` next to this notebook:

| File | Contents |
|---|---|
| `cartpole_dqn/environment.py` | Stage 1 inspection, seeded random baseline, state stats, histogram & dynamics visualization |
| `cartpole_dqn/replay_buffer.py` | `ReplayBuffer` (fixed-capacity circular transition memory) |
| `cartpole_dqn/network.py` | `DQN`, `DeepDQN`, `WideDQN`, `build_network`, `infer_network_metadata` |
| `cartpole_dqn/training.py` | `train_batch`, `train_episode`, `DQNTrainer`, `train_dqn`, `validate_agent`, `evaluate_agent`, `assert_disjoint_seeds` |
| `cartpole_dqn/utils.py` | plots, `compute_q_value_diagnostics`, architecture-aware `save_model`/`load_model`, seeding, GIF recording |
| `cartpole_dqn/simulation.py` | `LiveCartPoleSimulation` (real-time Gymnasium + trained DQN controller for `dashboard.py`) |
| `cartpole_dqn/logging_utils.py` | structured Python logging and `tqdm` progress bars |

**How to run:** `pip install -r requirements.txt`, then "Run All" (or `python -m nbconvert --to notebook --execute --inplace cartpole_dqn_project.ipynb`).
By default `RETRAIN = False` loads the finished 600-episode run from `results/` so the notebook re-executes in under a minute. Set `RETRAIN = True` in Stage 3 to retrain from scratch inside the notebook.
""")

code(r"""
%matplotlib inline
import json, os, sys, tempfile, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# Make the package importable when the notebook runs from the project folder.
sys.path.insert(0, os.getcwd())

from cartpole_dqn import (
    STATE_VARIABLE_DESCRIPTIONS,
    inspect_environment, run_random_agent, evaluate_random_baseline,
    collect_state_statistics, plot_random_rewards_histogram, plot_environment_dynamics,
    ReplayBuffer, DQN, DeepDQN, WideDQN, build_network,
    DEFAULT_VAL_SEEDS, DEFAULT_EVAL_SEED, assert_disjoint_seeds,
    DQNTrainer, train_batch, train_episode, train_dqn, validate_agent, evaluate_agent,
    set_seed, save_model, load_model, compute_q_value_diagnostics,
    plot_training_progress, plot_epsilon_decay, plot_policy, plot_q_values,
    plot_sweep_heatmap, plot_grid27_heatmap, plot_grid27_overview,
    plot_buffer_comparison, plot_architecture_comparison,
    plot_target_update_comparison, plot_exploration_comparison,
    inspect_gif, record_episode_gif,
)

import gymnasium as gym
torch.set_num_threads(1)
set_seed(42)
plt.rcParams["figure.dpi"] = 110

RESULTS = "results"
RETRAIN = False          # Set True to train the 600-episode main agent from scratch here
print("gymnasium", gym.__version__, "| torch", torch.__version__, "| numpy", np.__version__)
print("Validation seeds (held-out):", DEFAULT_VAL_SEEDS, "| Final eval seed start:", DEFAULT_EVAL_SEED)
""")

md(r"""
## Stage 1 - Environment Setup and Understanding

CartPole is a **Markov Decision Process** $(S, A, P, R, \gamma)$:

* **State** $s \in \mathbb{R}^4$: cart position ($x$), cart velocity ($\dot{x}$), pole angle ($\theta$), pole angular velocity ($\dot{\theta}$).
* **Actions** $A = \{0, 1\}$: push the cart left (`0`) or right (`1`).
* **Transition** $P(s' \mid s, a)$: deterministic rigid-body physics with uniformly sampled initial perturbation in $[-0.05, +0.05]$.
* **Reward** $R = +1$ for every surviving timestep.
* **Discount** $\gamma = 0.99$. The episode terminates when the pole tilts beyond $\pm 12^\circ$ ($\pm 0.2095\text{ rad}$) or the cart leaves $\pm 2.4$, and truncates at the 500-step cap.
""")

code(r"""
# Task 1.1 - Environment initialization and parameter inspection
env = gym.make("CartPole-v1")          # headless mode inside notebook
observation, info = env.reset(seed=0)

print("State space shape:", env.observation_space.shape)
print("Action space size:", env.action_space.n)
print("Initial observation:", observation)
print("Maximum episode steps:", env.spec.max_episode_steps)
print()
print("Observation space low :", env.observation_space.low)
print("Observation space high:", env.observation_space.high)
print("Reward per step: +1.0 | discount factor gamma: 0.99")
""")

code(r"""
# Task 1.2 - Reproducible random agent baseline (seeding both env and action_space)
random_rewards_5 = run_random_agent(env=env, episodes=5, seed=1)
for i, r in enumerate(random_rewards_5, 1):
    print(f"Episode {i}: Reward = {r:.1f}")
print(f"Average random reward (5 episodes): {np.mean(random_rewards_5):.1f}")

random_rewards_100 = run_random_agent(env=env, episodes=100, seed=1000)
print(
    f"Average over 100 random episodes: {np.mean(random_rewards_100):.1f} "
    f"+- {np.std(random_rewards_100):.1f} "
    f"(min {min(random_rewards_100):.0f}, median {np.median(random_rewards_100):.1f}, "
    f"max {max(random_rewards_100):.0f})"
)
""")

code(r"""
# Stage 1 Deliverable 2 - Histogram of random agent rewards
plot_random_rewards_histogram(
    random_rewards_100,
    path=os.path.join(RESULTS, "plots", "random_baseline_hist.png"),
    show=True,
)
""")

code(r"""
# Stage 1 Deliverable 3 - Empirical state variable ranges over 100 random episodes
env.close()  # Close Stage 1 exploratory environment cleanly
stats = collect_state_statistics(episodes=100, seed=1000)
print(f"Collected {stats['n_transitions']} transitions across {stats['episodes']} random episodes (env closed cleanly)")
display(pd.DataFrame(stats["rows"])[[
    "variable", "obs_low", "obs_high", "termination", "emp_min", "emp_max", "emp_mean", "emp_std"
]].round(3))
""")

md(r"""
**Observations on the four state variables (bounds vs. termination thresholds)**

| # | State Variable | Meaning | Observation-Space Limits | Episode Termination Threshold | Empirical Range (100 Random Eps) |
|---|---|---|---|---|---|
| 1 | **Cart Position ($x$)** | Horizontal position of the cart along the track (`0` is center). | $[-4.8,\; +4.8]$ | Episode terminates if $\lvert x \rvert > 2.4$. | $[-0.716,\; +0.218]$ |
| 2 | **Cart Velocity ($\dot{x}$)** | Linear velocity of the cart (positive = moving right). | $(-\infty,\; +\infty)$ | No direct termination threshold. | $[-2.685,\; +1.732]$ |
| 3 | **Pole Angle ($\theta$)** | Angle of the pole from vertical upright (radians; positive = leaning right). | $[-0.4189,\; +0.4189]\text{ rad}$ ($\pm 24^\circ$) | Episode terminates if $\lvert \theta \rvert > 0.2095\text{ rad}$ ($\pm 12^\circ$). | $[-0.209,\; +0.209]\text{ rad}$ |
| 4 | **Pole Angular Velocity ($\dot{\theta}$)** | Rate of change of the pole angle (rad/s); predicts imminent tipping. | $(-\infty,\; +\infty)$ | No direct termination threshold. | $[-2.615,\; +2.517]\text{ rad/s}$ |

**Key takeaway:** Gymnasium's `observation_space` box is deliberately twice as wide as the actual termination limits for $x$ and $\theta$ ($\pm 4.8$ vs. $\pm 2.4$ and $\pm 24^\circ$ vs. $\pm 12^\circ$), while the two velocities are unbounded. Under random actions, the pole almost always fails via the angle threshold within ~21 steps (mean **20.7 ± 10.9**, max **63**), long before the cart approaches $\pm 2.4$.
""")

code(r"""
# Stage 1 Visual Demonstration of Environment Dynamics (rendered Gymnasium frames + 4 state trajectories)
plot_environment_dynamics(
    seed=1000,
    path=os.path.join(RESULTS, "plots", "environment_dynamics.png"),
    show=True,
)
""")

md(r"""
## Stage 2 - Building the Q-Learning Foundation

* **Experience replay (`ReplayBuffer`):** Stores `(state, action, reward, next_state, done)` transitions in a fixed-capacity circular buffer (`push`, `sample`, `__len__`) and samples uniform random mini-batches to break temporal correlation and reuse transitions.
* **Q-network (`DQN`):** Default two-hidden-layer MLP (`4 -> 128 -> 128 -> 2`, ReLU hidden activations, unbounded linear outputs, 17,410 trainable parameters). The two output units represent estimated expected discounted returns:
  * Output `0` = $Q(s, \text{left})$: expected cumulative discounted reward if the cart is pushed left now and follows the greedy policy thereafter.
  * Output `1` = $Q(s, \text{right})$: expected cumulative discounted reward if the cart is pushed right now and follows the greedy policy thereafter.
* **Epsilon-greedy exploration (`act`):** Explores uniformly at random with probability $\epsilon$ and exploits $\arg\max_a Q(s, a)$ with probability $1 - \epsilon$ ($\epsilon = 1.0$ = full random exploration; $\epsilon = 0.0$ = fully deterministic greedy exploitation).
* **Basic training loop (`train_episode`):** Combines six core steps: (1) select an $\epsilon$-greedy action, (2) step the Gymnasium environment, (3) store `(state, action, reward, next_state, done)` in `ReplayBuffer`, (4) sample a random mini-batch once enough transitions accumulate, (5) update the online Q-network via `train_batch()`, and (6) periodically synchronize the frozen target network.
* **Terminated vs. truncated semantics:** Both `terminated` (pole fell / cart out of bounds) and `truncated` (CartPole-v1's 500-step time cap) end the episode loop. By default `done = terminated or truncated` matches the assignment's starter specification (`bootstrap_on_truncation=False`, with `True` retained as an optional flag).
""")

code(r"""
# Task 2.1 - Experience replay buffer demonstration across multiple capacities
for cap in (5, 50, 1000):
    buf = ReplayBuffer(capacity=cap)
    for i in range(cap + 12):
        buf.push(
            np.array([float(i), 0.0, 0.0, 0.0], dtype=np.float32),
            i % 2, 1.0,
            np.array([float(i + 1), 0.0, 0.0, 0.0], dtype=np.float32),
            False,
        )
    batch_n = min(4, cap)
    s, a, r, ns, d = buf.sample(batch_n)
    oldest = min(int(t[0][0]) for t in buf.buffer)
    newest = max(int(t[0][0]) for t in buf.buffer)
    print(
        f"capacity={cap:4d} | pushed={cap+12:4d} | len={len(buf):4d} | "
        f"surviving range=[{oldest}..{newest}] | sample shapes={s.shape},{a.shape},{r.shape},{ns.shape},{d.shape}"
    )
""")

code(r"""
# Task 2.2 - Q-network architecture, configurable hidden dims, forward pass & epsilon-greedy checks
for hd in (64, 128, 256):
    m = DQN(state_dim=4, action_dim=2, hidden_dim=hd)
    out = m(torch.randn(5, 4))
    n_p = sum(p.numel() for p in m.parameters())
    print(f"DQN(hidden_dim={hd:3d}) -> batch output shape {tuple(out.shape)} | params={n_p:,}")

net = DQN(state_dim=4, action_dim=2, hidden_dim=128)
demo_state = np.array([0.02, 0.1, -0.03, 0.05], dtype=np.float32)
q = net.q_values(demo_state)
greedy_action = int(q.argmax().item())
print("\nQ-values for one state:", q.numpy().round(3), "-> greedy action:", greedy_action)

eps1_actions = [net.act(demo_state, epsilon=1.0) for _ in range(100)]
eps0_actions = [net.act(demo_state, epsilon=0.0) for _ in range(20)]
print(f"epsilon=1.0 (100 draws): left={eps1_actions.count(0)}, right={eps1_actions.count(1)} (random exploration verified)")
print(f"epsilon=0.0 (20 draws) : unique actions={set(eps0_actions)} == {{{greedy_action}}} (pure greedy verified)")
""")

code(r"""
# Task 2.3 - Basic training loop structure (`train_episode`) demonstration
set_seed(42)
stage2_env = gym.make("CartPole-v1")
try:
    q_s2 = DQN(4, 2, hidden_dim=64)
    target_s2 = DQN(4, 2, hidden_dim=64)
    target_s2.load_state_dict(q_s2.state_dict())
    opt_s2 = torch.optim.Adam(q_s2.parameters(), lr=1e-3)
    buf_s2 = ReplayBuffer(capacity=1000)

    step = 0
    for ep in range(5):
        ep_reward, ep_info = train_episode(
            stage2_env, q_s2, target_s2, opt_s2, buf_s2,
            batch_size=32, gamma=0.99, start_step=step, seed=42 + ep, return_info=True,
        )
        step = ep_info["end_step"]
        print(
            f"Stage 2 train_episode {ep+1}: reward={ep_reward:5.1f} | steps={ep_info['steps']:3d} | "
            f"buffer={len(buf_s2):3d} | grad_updates={ep_info['updates']:3d} | mean_loss={ep_info['mean_loss']:.4f}"
        )
finally:
    stage2_env.close()
""")

md(r"""
## Stage 3 - Complete DQN Implementation

The **Bellman optimality target** is computed with a frozen **target network**:

$$y = r + \gamma (1 - d) \max_{a'} Q_{\text{target}}(s', a')$$

`train_batch` minimizes MSE loss between $Q_{\text{online}}(s, a)$ and $y$ with Adam and gradient norm clipping (`1.0`).

**Strict training / validation / test split:**
* **Training episodes:** seeds `42..641` (600 episodes), epsilon-greedy exploration, gradient updates active.
* **Validation checkpoints:** strictly disjoint held-out seeds **`50000..50004`** (5 episodes every 50 training episodes and at the end), pure greedy ($\epsilon = 0$), separate `eval_env`, zero weight updates and zero replay buffer writes.
* **Final evaluation:** 100 fresh unseen greedy episodes on seeds **`12345..12444`** (never used for model selection).
* `assert_disjoint_seeds()` checks at initialization that these three splits never collide.
* **Model selection:** `DQNTrainer` tracks both final-episode weights and best-validation weights; `use_best_network()` selects the best-validation checkpoint for saving and final evaluation.
* **Target-network refresh cadence (`target_update_freq`):** The assignment's example function uses `target_update_freq = 10`; our main 600-episode run uses `target_update_freq = 1` because episode lengths grow toward CartPole-v1's 500-step cap, causing 10-episode freezing to introduce severe target staleness (verified via a controlled 600-episode ablation in Section 5.4: **500.0 ± 0.0** vs. **215.5 ± 19.0**).
* **500-step horizon cap:** Gymnasium `CartPole-v1` truncates episodes at 500 steps; achieving `500.0` means sustaining balance for the maximum allowed episode duration (exceeding both the assignment's `195` threshold and Gymnasium's `475` solved criterion).
""")

code(r"""
# Task 3.1 - Bellman update verification (TD error shrinks against a fixed target network)
demo_buffer = ReplayBuffer(2000)
demo_env = gym.make("CartPole-v1")
try:
    demo_env.action_space.seed(0)
    s, _ = demo_env.reset(seed=0)
    for _ in range(2000):
        a = demo_env.action_space.sample()
        ns, r, te, tr, _ = demo_env.step(a)
        demo_buffer.push(s, a, r, ns, te or tr)
        s = ns
        if te or tr:
            s, _ = demo_env.reset()
finally:
    demo_env.close()

q_net = DQN(4, 2, 128)
target_net = DQN(4, 2, 128)
target_net.load_state_dict(q_net.state_dict())
opt = torch.optim.Adam(q_net.parameters(), lr=1e-3)

first_loss, first_td = train_batch(q_net, target_net, opt, demo_buffer, 64, 0.99)
for _ in range(200):
    last_loss, last_td = train_batch(q_net, target_net, opt, demo_buffer, 64, 0.99)
print(f"loss before: {first_loss:.4f} | mean |TD error|: {first_td:.4f}")
print(f"loss after 200 updates: {last_loss:.4f} | mean |TD error|: {last_td:.4f}")
""")

code(r"""
# Task 3.2 & 3.3 - Main 600-episode training run (or load finished run when RETRAIN=False)
if RETRAIN:
    t0 = time.time()
    env_train = gym.make("CartPole-v1")
    trainer = DQNTrainer(
        env_train, episodes=600, hidden_dim=128, lr=1e-3,
        buffer_capacity=10000, batch_size=64, gamma=0.99,
        target_update_freq=1, epsilon_decay=200, seed=42,
        val_every=50, val_episodes=5, val_seeds=DEFAULT_VAL_SEEDS,
    )
    try:
        history = trainer.train()
        q_network = trainer.use_best_network()
        print(f"training took {time.time() - t0:.1f} s ({trainer.global_step} steps)")
        print(f"best validation {trainer.best_val:.1f} at episode {trainer.best_episode} "
              f"(selected: {history['selected_checkpoint']})")
    finally:
        trainer.close()
        env_train.close()
else:
    with open(os.path.join(RESULTS, "training_log.json"), encoding="utf-8") as f:
        log = json.load(f)
    q_network, checkpoint = load_model(os.path.join(RESULTS, "cartpole_dqn.pth"))
    history = {
        "config": log["config"],
        "training_rewards": log["training_rewards"],
        "episode_steps": log["episode_steps"],
        "episode_losses": log["episode_losses"],
        "episode_td_error": log["episode_td_error"],
        "epsilons": log["epsilons"],
        "validation": log["validation"],
        "best_val": log["best_val"],
        "best_episode": log["best_episode"],
        "selected_checkpoint": log.get("selected_checkpoint", "best_val"),
    }
    print(f"loaded run: {log['episodes']} episodes, {log['total_steps']} steps, "
          f"{log['wall_time_s']:.1f} s training")
    print(f"best validation {log['best_val']:.1f} at episode {log['best_episode']} "
          f"(selected: {history['selected_checkpoint']}, val seeds: {log['config'].get('val_seeds')})")

print("validation checkpoints:", [(v["episode"], round(v["mean"], 1)) for v in history["validation"]])
""")

code(r"""
# Live sanity check: short fresh run from scratch + disjoint seed verification
assert_disjoint_seeds(train_seed=42, train_episodes=600, val_seeds=DEFAULT_VAL_SEEDS, eval_seed=DEFAULT_EVAL_SEED)
print("Disjoint train/validation/test seed assertion passed cleanly.")

set_seed(7)
quick_env = gym.make("CartPole-v1")
quick = DQNTrainer(quick_env, episodes=15, seed=7, verbose=False, val_every=5)
try:
    t0 = time.time()
    quick_history = quick.train()
    print(f"15 fresh episodes in {time.time() - t0:.1f} s ({quick.global_step} steps), "
          f"mean return {np.mean(quick_history['training_rewards']):.1f}, "
          f"best val {quick_history['best_val']:.1f}")
    print("episode returns:", [int(r) for r in quick_history["training_rewards"]])
finally:
    quick.close()
    quick_env.close()
""")

code(r"""
plot_epsilon_decay(history, path=os.path.join(RESULTS, "plots", "epsilon_decay.png"), show=True)
print(f"Epsilon decays from {history['epsilons'][0]:.3f} (ep 0) to "
      f"{history['epsilons'][min(200, len(history['epsilons'])-1)]:.3f} (ep 200) and "
      f"{history['epsilons'][-1]:.3f} (final ep {len(history['epsilons'])-1}).")
""")

md(r"""
## Stage 4 - Visualization and Analysis
""")

code(r"""
# Task 4.1 - Learning curves (raw return, aligned 20-ep moving average, greedy validation, MSE TD loss)
plot_training_progress(history, path=os.path.join(RESULTS, "plots", "training_curves.png"), show=True)
""")

code(r"""
# Task 4.2 - Required 20x20 greedy policy grid ([-2.4, 2.4] x [-0.2, 0.2]) plus detailed policy & Q-value maps
positions_20 = np.linspace(-2.4, 2.4, 20)
angles_20 = np.linspace(-0.2, 0.2, 20)
policy_grid_20 = np.zeros((20, 20), dtype=int)
for i, pos in enumerate(positions_20):
    for j, ang in enumerate(angles_20):
        policy_grid_20[i, j] = q_network.act(np.array([pos, 0.0, ang, 0.0], dtype=np.float32), epsilon=0.0)
print(
    f"20x20 policy grid computed: shape={policy_grid_20.shape} | "
    f"push_left={(policy_grid_20 == 0).sum()} cells, push_right={(policy_grid_20 == 1).sum()} cells"
)

plot_policy(
    q_network,
    path=os.path.join(RESULTS, "plots", "policy_20x20.png"),
    n=20,
    angle_limit=0.2,
    title="Greedy policy in state space (20x20 grid, velocities = 0)",
    show=True,
)
plot_policy(q_network, path=os.path.join(RESULTS, "plots", "policy.png"), show=True)
plot_q_values(q_network, path=os.path.join(RESULTS, "plots", "q_values.png"), show=True)

diag = compute_q_value_diagnostics(q_network, n=60, gamma=0.99)
print(f"Theoretical infinite-horizon upper bound for r=+1, gamma=0.99: {diag['theoretical_inf_bound']:.1f} (500-step cap: {diag['theoretical_500_bound']:.2f})")
print(f"Predicted Q([0, 0, 0, 0]) = [{diag['q0_left']:.2f}, {diag['q0_right']:.2f}] (ratio {diag['overestimation_ratio_center']:.2f}x theoretical bound)")
print(f"Grid Q(left)  range: [{diag['ql_min']:.2f}, {diag['ql_max']:.2f}]")
print(f"Grid Q(right) range: [{diag['qr_min']:.2f}, {diag['qr_max']:.2f}]")
print(f"Grid Q(right) - Q(left) range: [{diag['diff_min']:.2f}, {diag['diff_max']:.2f}]")
print(f"Grid states exceeding theoretical bound 100.0: {diag['pct_grid_over_theoretical_bound']:.1f}%")
""")

md(r"""
**Diagnostic note on Q-value overestimation and out-of-distribution extrapolation:**

Under $\gamma = 0.99$ and $r = +1$ per step, the true discounted return $Q^*(s, a)$ is mathematically bounded in $[0, 100.0]$ (and at most $99.34$ under a 500-step cap). Yet the trained vanilla DQN predicts $Q([0,0,0,0]) \approx 179$ near the center of the track and extrapolates down to $-57.4$ for $Q(\text{right})$ in rarely visited corner states ($\lvert x \rvert > 1.8$, large $\theta$, zero velocity). Two standard mechanisms cause this:
1. **Maximization bias + bootstrapping:** Taking $\max_{a'} Q_{\text{target}}(s', a')$ in the Bellman target systematically selects positive approximation errors, amplified by rapid target updates (`target_update_freq = 1`) and MSE regression.
2. **Out-of-distribution (OOD) MLP extrapolation:** A solved agent spends almost all its time near $x \in [-0.5, +0.5]$ and small $\theta$, leaving extreme grid corners poorly constrained.

Crucially, because the positive offset shifts both action values similarly within the visited balancing manifold, the *relative preference* $\arg\max_a Q(s, a)$ still produces a perfect balancing policy (**500.0 ± 0.0** over 100 greedy episodes). **Double DQN** (decoupling action selection with $Q_{\text{online}}$ from action evaluation with $Q_{\text{target}}$) is the principled architectural fix to suppress this overestimation.
""")

code(r"""
# Task 4.3 - Model save & load round-trip across Shallow, Deep, and Wide (using temp dir so no stray files remain)
probe = np.array([[0.1, -0.2, 0.03, 0.4], [-1.0, 0.5, -0.1, -0.3]], dtype=np.float32)
probe_t = torch.as_tensor(probe)

with tempfile.TemporaryDirectory() as tmpdir:
    # 1) Trained main model round-trip
    p_main = os.path.join(tmpdir, "main_roundtrip.pth")
    save_model(q_network, history, p_main)
    reloaded, ckpt = load_model(p_main)
    print("Main model identical Q-values after reload:",
          bool(np.allclose(q_network(probe_t).detach().numpy(), reloaded(probe_t).detach().numpy())),
          "| arch:", ckpt["arch"], "| hidden_dims:", ckpt["hidden_dims"])

    # 2) Verify Deep and Wide round-trip even without history/config metadata
    for arch_name in ("Shallow", "Deep", "Wide"):
        m = build_network(arch_name, 4, 2, 128)
        p_arch = os.path.join(tmpdir, f"{arch_name}.pth")
        save_model(m, history=None, path=p_arch)
        m_reloaded, m_ckpt = load_model(p_arch)
        ok = bool(torch.allclose(m(probe_t), m_reloaded(probe_t)))
        print(f"  {arch_name:7s} (history=None) -> loaded {type(m_reloaded).__name__:7s} | identical={ok}")
""")

code(r"""
# Final evaluation of selected best-validation checkpoint: 100 unseen greedy episodes (seeds 12345..12444)
evaluation = evaluate_agent(q_network, episodes=100, seed=DEFAULT_EVAL_SEED)
print(f"episodes           : {evaluation['episodes']}")
print(f"mean return        : {evaluation['mean']:.1f}")
print(f"std                : {evaluation['std']:.1f}")
print(f"min / median / max : {evaluation['min']:.0f} / {evaluation['median']:.0f} / {evaluation['max']:.0f}")
print(f"episodes reaching 500 steps: {evaluation['solved_500']}/{evaluation['episodes']} ({evaluation['success_rate']:.1f}%)")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(evaluation["returns"], bins=20, color="#2ca02c", edgecolor="white")
ax.set_xlabel("Episode return")
ax.set_ylabel("Episodes")
ax.set_title("Trained agent - 100 unseen greedy evaluation episodes (seeds 12345..12444)")
ax.grid(alpha=0.25)
plt.show()
""")

code(r"""
# Stage 4 Deliverable 3 - Recorded animated GIF demonstration (programmatically verified)
gif_path = os.path.join(RESULTS, "videos", "cartpole_agent.gif")
gif_info = record_episode_gif(q_network, gif_path, seed=7, return_info=True)
verified = inspect_gif(gif_path)
assert verified["gif_frames"] == gif_info["gif_frames"]
print(f"episode steps survived : {gif_info['episode_steps']} (reward={gif_info['episode_reward']:.1f}, seed={gif_info['seed']})")
print(f"actual stored GIF frames: {verified['gif_frames']} (after Pillow lossless merging of identical consecutive frames)")
print(f"playback duration      : {verified['total_duration_ms'] / 1000.0:.2f} s | resolution: {verified['size']}")

from IPython.display import Image, display
display(Image(filename=gif_path))
""")

md(r"""
## Stage 5 - Experimentation

All experiments below are loaded directly from verified raw JSON logs in `results/grid27/` and `results/jobs/` using strictly disjoint validation seeds **`(50000..50004)`**, final 100-episode greedy test evaluation on **`(12345..12444)`**, and validation-based model selection (`use_best_network()`).

### 5.1 Experiment 1 — Complete 27-Configuration Hyperparameter Grid (`3 × 3 × 3`)

The full assignment grid crosses all three required hyperparameters (`200` episodes each, `seed = 42`, `batch_size = 64`, `gamma = 0.99`, `target_update_freq = 1`, validation every 50 episodes on seeds `50000..50004`):
* `learning_rates` $\in \{10^{-2}, 10^{-3}, 10^{-4}\}$
* `hidden_dims` $\in \{64, 128, 256\}$
* `buffer_sizes` $\in \{1{,}000,\; 10{,}000,\; 50{,}000\}$

Executed via `scripts/run_grid27.py`, reusing the 9 exact-matching `buffer_capacity = 10,000` runs from `results/jobs/sweep_*.json` and running all 18 remaining configurations (`buffer_capacity` $\in \{1{,}000, 50{,}000\}$). Hyperparameter selection uses **validation performance (`best_val`)**, never the final test set.
""")

code(r"""
with open(os.path.join(RESULTS, "grid27", "summary.json"), encoding="utf-8") as f:
    grid27 = json.load(f)

grid27_df = pd.DataFrame(grid27["records"])
best_val_cfg = grid27["best_by_validation"]
print(
    f"Grid27 completed: {grid27['completed_configs']}/{grid27['total_configs']} "
    f"(reused={grid27['reused_configs']}, newly_executed={grid27['newly_executed_configs']})"
)
print(
    f"Best configuration by validation: {best_val_cfg['id']} "
    f"(lr={best_val_cfg['lr']:g}, hidden_dim={best_val_cfg['hidden_dim']}, "
    f"buffer={best_val_cfg['buffer_capacity']:,}) -> "
    f"best_val={best_val_cfg['best_val']:.1f}, final_val={best_val_cfg['final_val']:.1f}, "
    f"conv_ep={best_val_cfg['convergence_episode']}"
)

display(grid27_df[[
    "buffer_capacity", "lr", "hidden_dim", "best_val", "best_episode",
    "final_val", "final_train_mean20", "convergence_episode",
    "final_epsilon", "wall_time_s", "source"
]])

print("\nMarginal means by learning rate:")
display(grid27_df.groupby("lr")[["best_val", "final_val", "final_train_mean20"]].mean().round(1))
print("Marginal means by hidden dimension:")
display(grid27_df.groupby("hidden_dim")[["best_val", "final_val", "final_train_mean20"]].mean().round(1))
print("Marginal means by replay buffer capacity:")
display(grid27_df.groupby("buffer_capacity")[["best_val", "final_val", "final_train_mean20"]].mean().round(1))

plot_grid27_overview(
    grid27["records"],
    metric="best_val",
    path=os.path.join(RESULTS, "grid27", "plots", "grid27_heatmaps_all.png"),
    show=True,
)
""")

md(r"""
**Key Empirical Observations from the 27-Configuration Grid (200 Episodes):**
* **Learning rate dominates stability:** `lr = 1e-3` achieves the highest mean `best_val` (**333.9**) and yields the top validation-selected configuration **`lr = 0.001, hidden_dim = 64, buffer = 50,000`** (`best_val = 500.0`, `final_val = 500.0`, converged at episode `63`). By contrast, `lr = 1e-2` is volatile: it reaches transient `500.0` peaks with `buffer = 1,000` before collapsing to `final_val = 92.6–112.6`, and stalls at `94.8–118.2` for widths 64 and 256 on larger buffers (lowest mean `final_val = 100.6`). `lr = 1e-4` progresses most smoothly (highest mean `final_val = 283.4` and `final_train_mean20 = 142.6`), except at the weakest cell in the entire grid (`lr = 1e-4, hidden = 64, buffer = 1,000` → `best_val = 40.8`, no convergence).
* **Larger width is not automatically better:** `hidden_dim = 128` leads on average `best_val` (**365.5**) over `256` (**297.8**) and `64` (**271.4**), though `256` attains the highest average `final_val` (**243.9**) at nearly double the training time.
* **Buffer capacity trade-off and 200-episode horizon effect:** `buffer = 1,000` attains a higher average transient peak (`349.0`) but suffers the sharpest late forgetting (lowest mean `final_val = 159.0` vs. `225.8` for `10,000` and `231.2` for `50,000`). On the 4 short-episode cells that collect fewer than `10,000` total steps in 200 episodes (`lr = 1e-2` across all widths and `lr = 1e-4, hidden = 64`), `10,000` and `50,000` never reach capacity and therefore yield identical trajectories — motivating the 400-episode buffer study below.

### 5.2 Supplementary Analysis — 400-Episode Replay Buffer Capacity Sweep (`1,000`, `10,000`, `50,000`)

Three controlled runs varying only `buffer_capacity` $\in \{1000, 10000, 50000\}$ for **400 episodes** (`lr=1e-3`, `hidden_dim=128`, `target_update_freq=1`, `seed=42`). Using 400 episodes (~51k–62k steps) guarantees the replay buffer fills past 10,000 transitions so all three capacities exhibit genuinely distinct memory dynamics.
""")

code(r"""
buffer_results = []
buf_rows = []
for cap in [1000, 10000, 50000]:
    path = os.path.join(RESULTS, "jobs", f"buffer_{cap}.json")
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    buffer_results.append(r)
    buf_rows.append({
        "buffer_capacity": cap,
        "total_steps": r["total_steps"],
        "best_val": round(r["best_val"], 1),
        "best_ep": r["best_episode"],
        "final_val": round(r["final_val"], 1),
        "final_train": round(r["final_train_mean20"], 1),
        "convergence_ep": r["convergence_episode"],
        "eval_mean": round(r["evaluation"]["mean"], 1),
        "eval_std": round(r["evaluation"]["std"], 1),
        "solved_500": r["evaluation"]["solved_500"],
        "train_s": round(r["wall_time_s"], 1),
    })
buf_df = pd.DataFrame(buf_rows)
display(buf_df)

plot_buffer_comparison(buffer_results, path=os.path.join(RESULTS, "plots", "buffer_comparison.png"), show=True)
""")

md(r"""
### 5.3 Experiment 3 — Architecture Comparison (`Shallow`, `Deep`, `Wide` - 500 Episodes Each)

Three architectures trained under identical hyperparameters (`lr=1e-3`, `buffer_capacity=10000`, `target_update_freq=1`, `seed=42`) for **500 episodes**:
* `Shallow` (`DQN`): `4 -> 128 -> 128 -> 2` (17,410 parameters)
* `Deep` (`DeepDQN`): `4 -> 256 -> 128 -> 64 -> 2` (42,562 parameters)
* `Wide` (`WideDQN`): `4 -> 512 -> 2` (3,586 parameters, single hidden layer)
""")

code(r"""
arch_results = []
arch_rows = []
for name in ["Shallow", "Deep", "Wide"]:
    path = os.path.join(RESULTS, "jobs", f"arch_{name}.json")
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    arch_results.append(r)
    n_params = sum(p.numel() for p in build_network(name, 4, 2, 128).parameters())
    arch_rows.append({
        "architecture": name,
        "params": n_params,
        "best_val": round(r["best_val"], 1),
        "best_ep": r["best_episode"],
        "final_val": round(r["final_val"], 1),
        "final_train": round(r["final_train_mean20"], 1),
        "convergence_ep": r["convergence_episode"],
        "eval_mean": round(r["evaluation"]["mean"], 1),
        "eval_std": round(r["evaluation"]["std"], 1),
        "solved_500": r["evaluation"]["solved_500"],
        "train_s": round(r["wall_time_s"], 1),
    })
arch_df = pd.DataFrame(arch_rows)
display(arch_df)

plot_architecture_comparison(arch_results, path=os.path.join(RESULTS, "plots", "arch_comparison.png"), show=True)
""")

md(r"""
### 5.4 Supplementary Controlled Analysis — Target-Network Update Frequency (`every 1` vs `every 10` Episodes)

Separate from the architecture comparison above, this controlled ablation compares the assignment's `target_update_freq = 10` example against `target_update_freq = 1` under **identical** settings: **600 episodes**, `Shallow` (128-128), `lr=1e-3`, `buffer_capacity=10000`, `seed=42`, disjoint validation seeds `(50000..50004)`, and best-validation model selection (`use_best_network()`). Only `target_update_freq` changes.
""")

code(r"""
with open(os.path.join(RESULTS, "jobs", "main.json"), encoding="utf-8") as f:
    tuf1 = json.load(f)
with open(os.path.join(RESULTS, "jobs", "tuf_10.json"), encoding="utf-8") as f:
    tuf10 = json.load(f)

def _tuf_row(r, label):
    return {
        "run": label,
        "episodes": r["episodes"],
        "best_val": round(r["best_val"], 1),
        "best_ep": r["best_episode"],
        "final_train": round(r["final_train_mean20"], 1),
        "convergence_ep": r["convergence_episode"],
        "eval_mean": round(r["evaluation"]["mean"], 1),
        "eval_std": round(r["evaluation"]["std"], 1),
        "solved_500": r["evaluation"]["solved_500"],
        "final_loss": round(r["final_loss"], 2),
        "train_s": round(r["wall_time_s"], 1),
    }

tuf_df = pd.DataFrame([
    _tuf_row(tuf10, "target update every 10 episodes"),
    _tuf_row(tuf1, "target update every 1 episode"),
])
display(tuf_df)

plot_target_update_comparison(
    tuf1, tuf10, path=os.path.join(RESULTS, "plots", "target_update_comparison.png"), show=True
)
""")

md(r"""
### 5.5 Experiment 5 — Exploration vs. Exploitation (Controlled Epsilon-Decay Comparison)

Three controlled 400-episode runs varying **only** the exponential decay constant `epsilon_decay` $\in \{30, 200, 800\}$ (`lr=1e-3`, `hidden_dim=128`, `buffer_capacity=10000`, `target_update_freq=1`, `seed=42`):

* **Why exploration is vital early:** At initialization $Q(s, a)$ is arbitrary; high $\epsilon$ forces diverse state-action coverage so the replay buffer records both recovery trajectories and failure boundaries.
* **Why exploitation dominates later:** Once accurate balancing Q-values form, random exploratory pushes frequently tip an otherwise balanced pole, limiting episode length and starving the buffer of deep steady-state transitions.
* **Too-fast decay (`decay=30`):** $\epsilon$ collapses toward `0.01` within ~140 episodes, risking premature commitment to suboptimal local strategies or brittle state coverage.
* **Too-slow decay (`decay=800`):** $\epsilon$ remains above `0.61` even at episode 400, injecting heavy random perturbations every step so training episodes stay short and full 500-step mastery is severely delayed.
""")

code(r"""
exp_results = []
exp_rows = []
for decay in [30, 200, 800]:
    path = os.path.join(RESULTS, "jobs", f"eps_decay_{decay}.json")
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    exp_results.append(r)
    exp_rows.append({
        "epsilon_decay": decay,
        "regime": "Fast" if decay < 100 else ("Balanced" if decay <= 300 else "Slow"),
        "final_epsilon": round(r["final_epsilon"], 4),
        "total_steps": r["total_steps"],
        "best_val": round(r["best_val"], 1),
        "best_ep": r["best_episode"],
        "final_val": round(r["final_val"], 1),
        "final_train": round(r["final_train_mean20"], 1),
        "convergence_ep": r["convergence_episode"],
        "eval_mean": round(r["evaluation"]["mean"], 1),
        "eval_std": round(r["evaluation"]["std"], 1),
        "solved_500": r["evaluation"]["solved_500"],
        "train_s": round(r["wall_time_s"], 1),
    })
exp_df = pd.DataFrame(exp_rows)
display(exp_df)

plot_exploration_comparison(
    exp_results, path=os.path.join(RESULTS, "plots", "exploration_comparison.png"), show=True
)
""")

md(r"""
## Conclusions & Five Cognitive Science Connections

### Key Empirical Findings
* **Main DQN result:** Achieves **500.0 ± 0.0** across 100 unseen greedy episodes (**100/100** at the 500-step cap), beating the seeded random baseline (**20.7 ± 10.9**) by **24.1×**.
* **Validation model selection is critical:** Late-episode validation oscillated down to `204.2` at episode 599; selecting the best held-out validation checkpoint (episode 300, `500.0`) ensures reliable deployment.
* **Full 27-configuration hyperparameter grid (200 eps, `3×3×3`):** All 27 cells completed (9 reused from exact matching `buffer=10,000` logs + 18 newly executed). Top validation-selected configuration: **`lr = 0.001, hidden_dim = 64, buffer = 50,000`** (`best_val = 500.0`, `final_val = 500.0`, converged ep `63`). Mean `best_val` by learning rate favors `1e-3` (`333.9`), while `1e-4` exhibits the smoothest late-stage retention (mean `final_val = 283.4`) and `1e-2` exhibits severe volatility (mean `final_val = 100.6`, collapsing after transient peaks at `buffer = 1,000`).
* **Supplementary replay buffer sweep (400 eps):** `10,000` achieves the best stability-recency balance (**500.0 ± 0.0**, `final_train = 291.6`), whereas `1,000` shows forgetting (`val` dips to `229.4`; eval `498.9`) and `50,000` retains stale early transitions (`final_train = 187.6`).
* **Architecture comparison (500 eps):** Multi-layer `Shallow` and `Deep` both solve at **500.0 ± 0.0 (100/100)**, whereas single-layer `Wide` (512) peaks at **424.3 ± 16.1 (0/100)**.
* **Supplementary target-network refresh ablation (600 eps):** Refreshing every 10 episodes (assignment example) plateaus at **215.5 ± 19.0 (0/100)**, whereas refreshing every episode solves at **500.0 ± 0.0 (100/100)**.
* **Exploration vs. Exploitation (400 eps):** Controlled comparison across `epsilon_decay` $\in \{30, 200, 800\}$ confirms the need for balanced decay (see Table 5.5 above and `report.pdf` Section 4.3).

---

### Five Cognitive Science Connections (Computational/Biological Parallels, Developed in Full in `report.pdf` Section 5.2)

*(Presented as computational parallels to cognitive neuroscience rather than claims of literal biophysical identity.)*

1. **Dopamine = Temporal Difference (TD) Error**
   * *Explanation:* TD learning adjusts value predictions proportionally to prediction error $\delta = r + \gamma \max_{a'} Q_{\text{target}}(s', a') - Q(s, a)$.
   * *Relationship to DQN:* Computed directly inside `train_batch()` (`td_error = target_q - current_q`) and logged as `episode_td_error`.
   * *Biological analogy:* Phasic midbrain dopamine neurons fire bursts for unexpected rewards ($\delta > 0$), stay at baseline when predicted ($\delta \approx 0$), and dip when expected rewards are omitted ($\delta < 0$) (Schultz, Dayan, & Montague, 1997).
   * *Limitations:* Biological dopamine broadcasts a scalar neuromodulatory signal guiding local plasticity rather than exact multi-layer backpropagation, and also encodes salience, novelty, and movement.

2. **Experience Replay = Memory Consolidation**
   * *Explanation:* Offline replay decorrelates sequential experiences and prevents catastrophic interference during incremental learning.
   * *Relationship to DQN:* `ReplayBuffer` stores transitions in circular memory and samples uniform mini-batches for gradient updates.
   * *Biological analogy:* Hippocampal place-cell reactivation during slow-wave sleep replays compressed waking trajectories to consolidate stable neocortical representations (Wilson & McNaughton, 1994).
   * *Limitations:* Biological replay is structured (forward/reverse sequences), salience-prioritized, and reconstructive — not uniform i.i.d. sampling from a verbatim ring buffer.

3. **Exploration vs. Exploitation (Curiosity vs. Habit / PFC)**
   * *Explanation:* Agents must balance testing uncertain actions for long-term gain against exploiting known high-value behaviors.
   * *Relationship to DQN:* Controlled via exponential $\epsilon$-greedy decay in `DQN.act()` and empirically tested across `decay = 30, 200, 800`.
   * *Biological analogy:* Frontopolar prefrontal cortex (Daw et al., 2006) and locus coeruleus norepinephrine mediate transitions between exploratory curiosity and focused habitual exploitation.
   * *Limitations:* $\epsilon$-greedy exploration is undirected random noise tied only to episode count, whereas biological exploration tracks epistemic uncertainty and information gain.

4. **Value-Based Decision Making (Orbitofrontal Cortex)**
   * *Explanation:* Decisions emerge by mapping candidate options onto a common expected-value scale and choosing the highest-value action.
   * *Relationship to DQN:* The Q-network outputs scalar action values $[Q(s, \text{left}), Q(s, \text{right})]$ and selects $\arg\max_a Q(s, a)$.
   * *Biological analogy:* Orbitofrontal cortex (OFC) neurons encode subjective economic values on a common currency scale to compare candidate choices (Padoa-Schioppa & Assad, 2006).
   * *Limitations:* OFC dynamically updates values under satiety or outcome devaluation, whereas DQN caches static discounted sums susceptible to maximization bias (~179 vs. 100 theoretical bound).

5. **Model-Free vs. Model-Based Learning (Basal Ganglia vs. Prefrontal Cortex)**
   * *Explanation:* Model-free control caches action values directly from rewards for rapid execution; model-based control learns transition physics $P(s' \mid s, a)$ for flexible planning.
   * *Relationship to DQN:* DQN is purely model-free — it learns reactive balancing policies via a single fast forward pass without modeling pendulum dynamics.
   * *Biological analogy:* Dual-system control balances fast habitual dorsolateral striatum / basal ganglia circuits against flexible prefrontal model-based planning (Daw, Niv, & Dayan, 2005).
   * *Limitations:* Unlike human cognition, vanilla DQN has zero model-based planner and cannot adapt immediately if pole physics or reward rules suddenly change.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
})
with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote", OUT, "with", len(cells), "cells")
