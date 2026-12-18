"""CartPole-v1 environment inspection, random baseline, and dynamics visualization."""

import os

import gymnasium as gym
import numpy as np

import matplotlib
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .logging_utils import get_logger

logger = get_logger("environment")

STATE_VARIABLE_DESCRIPTIONS = [
    {
        "index": 0,
        "name": "Cart Position",
        "symbol": "x",
        "unit": "m",
        "meaning": "Horizontal position of the cart along the track (0 is center; positive is right).",
        "obs_low": -4.8,
        "obs_high": 4.8,
        "termination": "|x| > 2.4",
        "termination_limit": 2.4,
    },
    {
        "index": 1,
        "name": "Cart Velocity",
        "symbol": "x_dot",
        "unit": "m/s",
        "meaning": "Linear horizontal velocity of the cart (positive = moving right, negative = moving left).",
        "obs_low": float("-inf"),
        "obs_high": float("inf"),
        "termination": "None",
        "termination_limit": None,
    },
    {
        "index": 2,
        "name": "Pole Angle",
        "symbol": "theta",
        "unit": "rad",
        "meaning": "Angle of the pole from upright vertical in radians (0 is vertical; positive = leaning right).",
        "obs_low": -0.41887903,
        "obs_high": 0.41887903,
        "termination": "|theta| > 0.2095 rad (12 deg)",
        "termination_limit": 0.20943951,
    },
    {
        "index": 3,
        "name": "Pole Angular Velocity",
        "symbol": "theta_dot",
        "unit": "rad/s",
        "meaning": "Rate of change of the pole angle; predicts imminent tipping before angle crosses +/-12 deg.",
        "obs_low": float("-inf"),
        "obs_high": float("inf"),
        "termination": "None",
        "termination_limit": None,
    },
]


def inspect_environment(env_name="CartPole-v1", seed=0, log_output=True):
    """Inspect CartPole-v1 observation/action specs and return environment metadata."""
    env = gym.make(env_name)
    try:
        initial_obs, info = env.reset(seed=seed)
        spec_info = {
            "env_name": env_name,
            "observation_space_shape": tuple(env.observation_space.shape),
            "action_space_size": int(env.action_space.n),
            "initial_observation": [float(x) for x in initial_obs],
            "max_episode_steps": int(env.spec.max_episode_steps),
            "obs_low": [float(x) for x in env.observation_space.low],
            "obs_high": [float(x) for x in env.observation_space.high],
            "reward_per_step": 1.0,
            "solved_threshold_v1": 475.0,
            "brief_threshold": 195.0,
            "state_variables": STATE_VARIABLE_DESCRIPTIONS,
        }
    finally:
        env.close()

    if log_output:
        logger.info("Environment initialized: %s", spec_info["env_name"])
        logger.info(
            "State space shape: %s | Action space size: %d | Max episode steps: %d",
            spec_info["observation_space_shape"],
            spec_info["action_space_size"],
            spec_info["max_episode_steps"],
        )
        logger.info(
            "Initial observation (seed=%s): %s",
            seed,
            np.round(spec_info["initial_observation"], 4).tolist(),
        )
    return spec_info


def run_random_agent(env=None, episodes=10, seed=None, log_episodes=False):
    """Run a uniform random policy and return per-episode rewards.

    Closes the environment only when created internally, preserving caller-owned
    environments across repeated calls.
    """
    owns_env = env is None
    if owns_env:
        env = gym.make("CartPole-v1")

    total_rewards = []
    try:
        if seed is not None:
            env.action_space.seed(seed)
        for episode in range(episodes):
            ep_seed = None if seed is None else seed + episode
            _, _ = env.reset(seed=ep_seed)
            episode_reward = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action = env.action_space.sample()
                _, reward, terminated, truncated, _ = env.step(action)
                episode_reward += float(reward)
            total_rewards.append(episode_reward)
            if log_episodes:
                logger.info("Random Episode %d/%d | Reward = %.1f", episode + 1, episodes, episode_reward)
    finally:
        if owns_env:
            env.close()
    return total_rewards


def evaluate_random_baseline(episodes=100, seed=1000, log_summary=True):
    rewards = run_random_agent(env=None, episodes=episodes, seed=seed, log_episodes=False)
    arr = np.asarray(rewards, dtype=np.float64)
    summary = {
        "episodes": int(episodes),
        "seed": int(seed),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "rewards": [float(r) for r in rewards],
    }
    if log_summary:
        logger.info(
            "Random baseline (%d eps, seed=%d): mean %.1f +- %.1f | min %.0f | median %.1f | max %.0f",
            episodes, seed, summary["mean"], summary["std"],
            summary["min"], summary["median"], summary["max"],
        )
    return summary


def collect_state_statistics(episodes=100, seed=1000):
    env = gym.make("CartPole-v1")
    all_states = []
    try:
        env.action_space.seed(seed)
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            terminated = truncated = False
            while not (terminated or truncated):
                all_states.append(obs.copy())
                obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
    finally:
        env.close()

    arr = np.asarray(all_states, dtype=np.float64)
    rows = []
    for var in STATE_VARIABLE_DESCRIPTIONS:
        idx = var["index"]
        rows.append({
            "variable": f"{var['name']} ({var['symbol']})",
            "unit": var["unit"],
            "meaning": var["meaning"],
            "obs_low": var["obs_low"],
            "obs_high": var["obs_high"],
            "termination": var["termination"],
            "emp_min": float(arr[:, idx].min()),
            "emp_max": float(arr[:, idx].max()),
            "emp_mean": float(arr[:, idx].mean()),
            "emp_std": float(arr[:, idx].std()),
        })
    return {
        "episodes": int(episodes),
        "seed": int(seed),
        "n_transitions": int(len(arr)),
        "state_min": arr.min(axis=0).tolist(),
        "state_max": arr.max(axis=0).tolist(),
        "state_mean": arr.mean(axis=0).tolist(),
        "state_std": arr.std(axis=0).tolist(),
        "rows": rows,
    }


def plot_random_rewards_histogram(rewards, path=None, show=False):
    arr = np.asarray(rewards, dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.hist(arr, bins=min(15, max(5, len(arr) // 5)), color="#4c72b0", edgecolor="white", alpha=0.92)
    ax.axvline(arr.mean(), color="#c44e52", linestyle="--", linewidth=2,
               label=f"Mean = {arr.mean():.1f} +- {arr.std():.1f}")
    ax.axvline(np.median(arr), color="#2ca02c", linestyle=":", linewidth=1.8,
               label=f"Median = {np.median(arr):.1f}")
    ax.set_xlabel("Episode return (steps survived)")
    ax.set_ylabel("Number of episodes")
    ax.set_title(f"Random Agent Baseline Reward Distribution ({len(arr)} episodes)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved random baseline histogram to %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def capture_environment_dynamics(seed=1000, max_steps=100):
    """Run one CartPole-v1 episode with rgb_array rendering to capture real dynamics."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    frames = []
    states = []
    actions = []
    rewards = []
    try:
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated) and len(states) < max_steps:
            states.append(obs.copy())
            frames.append(env.render())
            action = int(env.action_space.sample())
            obs, reward, terminated, truncated, _ = env.step(action)
            actions.append(action)
            rewards.append(float(reward))
        # Include the post-termination state and frame so len(frames) == steps + 1.
        states.append(obs.copy())
        frames.append(env.render())
    finally:
        env.close()

    return {
        "seed": int(seed),
        "steps": len(actions),
        "total_reward": float(sum(rewards)),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "states": np.asarray(states, dtype=np.float32),
        "actions": actions,
        "frames": frames,
    }


def plot_environment_dynamics(seed=1000, path=None, show=False):
    """Visualize CartPole dynamics: rendered keyframes + 4 state trajectories."""
    dyn = capture_environment_dynamics(seed=seed)
    frames = dyn["frames"]
    states = dyn["states"]
    n_frames = len(frames)
    n_panels = min(5, n_frames)
    sample_idx = np.linspace(0, n_frames - 1, n_panels, dtype=int)

    fig = plt.figure(figsize=(13.5, 6.8))
    gs = fig.add_gridspec(2, n_panels, height_ratios=[1.1, 1.35], hspace=0.38, wspace=0.22)

    for col, idx in enumerate(sample_idx):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(frames[idx])
        theta_deg = np.degrees(states[idx, 2])
        ax.set_title(f"Step {idx}\nx={states[idx, 0]:+.2f}, θ={theta_deg:+.1f}°", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])

    sub_gs = gs[1, :].subgridspec(1, 4, wspace=0.32)
    t = np.arange(len(states))
    specs = [
        (0, "Cart Position x (m)", 2.4, "#4c72b0"),
        (1, "Cart Velocity x_dot (m/s)", None, "#55a868"),
        (2, "Pole Angle theta (rad)", 0.2095, "#c44e52"),
        (3, "Pole Ang. Vel. (rad/s)", None, "#8172b3"),
    ]
    for pos_idx, (col_idx, title, limit, color) in enumerate(specs):
        ax = fig.add_subplot(sub_gs[0, pos_idx])
        ax.plot(t, states[:, col_idx], color=color, linewidth=2.0, marker="o", markersize=2.5)
        if limit is not None:
            ax.axhline(limit, color="red", linestyle="--", linewidth=1.0, alpha=0.8, label=f"±{limit}")
            ax.axhline(-limit, color="red", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.legend(fontsize=7.5, loc="best")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Timestep", fontsize=8.5)
        ax.grid(alpha=0.25)

    fig.suptitle(
        f"CartPole-v1 Environment Dynamics Demonstration (Random Episode, seed={seed}, {dyn['steps']} steps)",
        fontsize=12.5,
        fontweight="bold",
    )
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved environment dynamics demonstration to %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig
