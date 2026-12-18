"""Seeding, checkpoint serialization, plotting, Q-value diagnostics, and GIF recording."""

import json
import os
import random

import numpy as np
import torch

import matplotlib
# Scripts run headless and save straight to PNG; inside a notebook keep the
# interactive/inline backend so figures appear in the output cells.
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .logging_utils import get_logger

logger = get_logger("utils")


def set_seed(seed=42):
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_model(q_network, history=None, path="cartpole_dqn.pth", extra=None):
    """Save network weights and training metadata to disk.

    Architecture type and layer dimensions are inferred directly from `q_network`
    so Shallow, Deep, and Wide checkpoints reload reliably even without `history`.
    """
    from .network import infer_network_metadata

    history = history or {}
    config = dict(history.get("config", {}))
    meta = infer_network_metadata(q_network)

    config.setdefault("arch", meta["arch"])
    config.setdefault("hidden_dim", meta["hidden_dim"])

    checkpoint = {
        "model_state_dict": q_network.state_dict(),
        "arch": meta["arch"],
        "hidden_dim": meta["hidden_dim"],
        "hidden_dims": meta["hidden_dims"],
        "state_dim": meta["state_dim"],
        "action_dim": meta["action_dim"],
        "config": config,
        "training_rewards": history.get("training_rewards", []),
        "validation_rewards": history.get("validation", history.get("validation_rewards", [])),
        "episode_losses": history.get("episode_losses", []),
        "epsilons": history.get("epsilons", []),
        "best_val": history.get("best_val"),
        "best_episode": history.get("best_episode"),
        "selected_checkpoint": history.get("selected_checkpoint"),
    }
    if extra:
        checkpoint.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(checkpoint, path)
    logger.info("Model saved to %s (arch=%s, hidden_dims=%s)", path, meta["arch"], meta["hidden_dims"])
    return path


def load_model(path="cartpole_dqn.pth", state_dim=None, action_dim=None):
    """Rebuild a network from a checkpoint and return (network, checkpoint).

    weights_only=False is required on torch >= 2.6 because the checkpoint
    contains a plain dict of lists, not just tensors. Backward compatible
    with checkpoints that only stored `arch`, `hidden_dim`, `state_dim`, and
    `action_dim` (or only `model_state_dict`).
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    from .network import build_network

    state_dict = checkpoint["model_state_dict"]
    arch = checkpoint.get("arch")
    inferred_state_dim = checkpoint.get("state_dim")
    inferred_action_dim = checkpoint.get("action_dim")
    inferred_hidden_dim = checkpoint.get("hidden_dim")

    # Fallback inference from raw state_dict weights for legacy checkpoints.
    weight_keys = [k for k in state_dict.keys() if k.endswith(".weight")]
    if weight_keys:
        first_w = state_dict[weight_keys[0]]
        last_w = state_dict[weight_keys[-1]]
        if inferred_state_dim is None:
            inferred_state_dim = int(first_w.shape[1])
        if inferred_action_dim is None:
            inferred_action_dim = int(last_w.shape[0])
        if inferred_hidden_dim is None:
            inferred_hidden_dim = int(first_w.shape[0])
        if arch is None:
            if len(weight_keys) == 4:
                arch = "Deep"
            elif len(weight_keys) == 2:
                arch = "Wide"
            else:
                arch = "Shallow"

    q_network = build_network(
        arch or "Shallow",
        state_dim or inferred_state_dim or 4,
        action_dim or inferred_action_dim or 2,
        inferred_hidden_dim or 128,
    )
    q_network.load_state_dict(state_dict)
    q_network.eval()
    logger.info(
        "Model loaded from %s (arch=%s, state_dim=%d, action_dim=%d, hidden_dim=%d)",
        path,
        arch or "Shallow",
        state_dim or inferred_state_dim or 4,
        action_dim or inferred_action_dim or 2,
        inferred_hidden_dim or 128,
    )
    return q_network, checkpoint


def plot_training_progress(history, path=None, show=False):
    """Plot raw episode returns, aligned moving average, greedy validation, and TD loss."""
    rewards = np.asarray(history["training_rewards"], dtype=float)
    losses = np.asarray(history["episode_losses"], dtype=float)
    validation = history.get("validation", history.get("validation_rewards", []))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ep_x = np.arange(len(rewards))
    axes[0, 0].plot(ep_x, rewards, alpha=0.45, linewidth=0.8, color="#4c72b0")
    axes[0, 0].set_title("Training return per episode")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Return (timesteps survived)")
    axes[0, 0].axhline(500, color="grey", linestyle=":", linewidth=1, label="500-step cap")
    axes[0, 0].legend(loc="upper left", fontsize=9)
    axes[0, 0].grid(alpha=0.25)

    window = min(20, max(1, len(rewards)))
    moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
    # Align x-coordinates to the ending episode of each rolling window.
    ma_x = np.arange(window - 1, len(rewards))
    axes[0, 1].plot(ma_x, moving_avg, color="#c44e52", linewidth=2)
    axes[0, 1].set_title(f"Moving average (window={window})")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("Average return")
    axes[0, 1].set_xlim(0, max(1, len(rewards) - 1))
    axes[0, 1].grid(alpha=0.25)

    if validation:
        eps = [v["episode"] for v in validation]
        means = [v["mean"] for v in validation]
        stds = [v["std"] for v in validation]
        axes[1, 0].plot(eps, means, "o-", color="#2ca02c", linewidth=2, label="greedy validation")
        axes[1, 0].fill_between(eps,
                                np.array(means) - np.array(stds),
                                np.array(means) + np.array(stds),
                                color="#2ca02c", alpha=0.18)
        axes[1, 0].axhline(195, color="r", linestyle="--", linewidth=1.2,
                           label="brief threshold (195)")
        axes[1, 0].axhline(475, color="#1f77b4", linestyle=":", linewidth=1.2,
                           label="CartPole-v1 solved (475)")
        axes[1, 0].legend(loc="lower right", fontsize=8.5)
    axes[1, 0].set_title("Validation performance (epsilon = 0)")
    axes[1, 0].set_xlabel("Training episode")
    axes[1, 0].set_ylabel("Mean validation return")
    axes[1, 0].grid(alpha=0.25)

    loss_x = np.arange(len(losses))
    axes[1, 1].plot(loss_x, losses, alpha=0.55, linewidth=0.8, color="#8172b3", label="episode mean")
    if len(losses) >= 20:
        smooth = np.convolve(losses, np.ones(20) / 20, mode="valid")
        smooth_x = np.arange(19, len(losses))
        axes[1, 1].plot(smooth_x, smooth, color="#4c72b0", linewidth=1.6, label="20-episode average")
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].set_title("Mean TD loss per episode")
    axes[1, 1].set_xlabel("Episode")
    axes[1, 1].set_ylabel("MSE loss")
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("CartPole-v1 DQN training", fontsize=14)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_epsilon_decay(history, path=None, show=False):
    """Plot the epsilon exploration-to-exploitation schedule across episodes."""
    eps = np.asarray(history["epsilons"], dtype=float)
    x = np.arange(len(eps))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, eps, color="#dd8452", linewidth=2, label="epsilon schedule")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Epsilon decay (exponential schedule)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)

    if len(eps) > 0:
        last_ep = len(eps) - 1
        last_val = float(eps[-1])
        ax.scatter([last_ep], [last_val], color="#c44e52", zorder=5, s=30)
        ax.annotate(
            f"ep {last_ep}: eps = {last_val:.3f}",
            xy=(last_ep, last_val),
            xytext=(max(0, last_ep * 0.62), min(0.92, last_val + 0.25)),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color="#444444"),
        )
        below_01 = np.where(eps <= 0.10)[0]
        if len(below_01) > 0:
            ep_01 = int(below_01[0])
            val_01 = float(eps[ep_01])
            ax.axhline(0.10, color="grey", linestyle=":", linewidth=1, label="eps = 0.10")
            ax.scatter([ep_01], [val_01], color="#4c72b0", zorder=5, s=26)
            ax.annotate(
                f"eps <= 0.10 at ep {ep_01}",
                xy=(ep_01, val_01),
                xytext=(max(0, ep_01 * 0.45), min(0.92, val_01 + 0.32)),
                fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#4c72b0"),
            )
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def _grid_q_values(q_network, positions, angles):
    """Evaluate Q-values over a 2D (cart position, pole angle) slice with zero velocities."""
    states = np.array([[p, 0.0, a, 0.0] for p in positions for a in angles],
                      dtype=np.float32)
    with torch.no_grad():
        q = q_network(torch.as_tensor(states)).numpy()
    # Reshape flat batch output into (n_positions, n_angles, action_dim) for heatmaps.
    q = q.reshape(len(positions), len(angles), -1)
    return q


def plot_policy(q_network, path=None, n=60, show=False, angle_limit=0.2095, title=None):
    """Plot the greedy action decision boundary over (cart position, pole angle)."""
    positions = np.linspace(-2.4, 2.4, n)
    angles = np.linspace(-angle_limit, angle_limit, n)
    q = _grid_q_values(q_network, positions, angles)
    policy = q.argmax(axis=2)  # shape (n_positions, n_angles); transposed below for imshow

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(policy.T, origin="lower", cmap="coolwarm",
                   extent=[positions[0], positions[-1], angles[0], angles[-1]],
                   aspect="auto", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1])
    cbar.ax.set_yticklabels(["0 = push left", "1 = push right"])
    ax.set_xlabel("Cart position")
    ax.set_ylabel("Pole angle (rad)")
    ax.set_title(title or "Greedy policy in state space (velocities = 0)")
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_q_values(q_network, path=None, n=60, show=False):
    """Plot Q(s, left), Q(s, right), and action advantage Q(right) - Q(left)."""
    positions = np.linspace(-2.4, 2.4, n)
    angles = np.linspace(-0.2095, 0.2095, n)
    q = _grid_q_values(q_network, positions, angles)
    extent = [positions[0], positions[-1], angles[0], angles[-1]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    titles = ["Q(s, push left)", "Q(s, push right)", "Q(right) - Q(left)"]
    for ax, data, title in zip(axes, [q[:, :, 0], q[:, :, 1], q[:, :, 1] - q[:, :, 0]], titles):
        im = ax.imshow(data.T, origin="lower", cmap="viridis", extent=extent,
                       aspect="auto", interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("Cart position")
        ax.set_ylabel("Pole angle (rad)")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def compute_q_value_diagnostics(q_network, n=60, gamma=0.99, max_steps=500):
    """Compute quantitative Q-value statistics and overestimation diagnostic.

    For CartPole-v1 with r = +1 per step and discount factor gamma, the exact
    infinite-horizon discounted return is bounded in [0, 1 / (1 - gamma)],
    and the finite 500-step return is bounded by (1 - gamma**500) / (1 - gamma).
    """
    positions = np.linspace(-2.4, 2.4, n)
    angles = np.linspace(-0.2095, 0.2095, n)
    q = _grid_q_values(q_network, positions, angles).reshape(-1, 2)
    q0 = q_network.q_values([0.0, 0.0, 0.0, 0.0]).numpy()
    theoretical_inf = float(1.0 / (1.0 - gamma))
    theoretical_cap = float((1.0 - gamma ** max_steps) / (1.0 - gamma))
    max_q_per_state = q.max(axis=1)
    pct_over = float(100.0 * np.mean(max_q_per_state > theoretical_inf))
    center_max = float(max(q0[0], q0[1]))
    return {
        "gamma": float(gamma),
        "theoretical_inf_bound": theoretical_inf,
        "theoretical_500_bound": theoretical_cap,
        "q0_left": float(q0[0]),
        "q0_right": float(q0[1]),
        "ql_min": float(q[:, 0].min()),
        "ql_max": float(q[:, 0].max()),
        "qr_min": float(q[:, 1].min()),
        "qr_max": float(q[:, 1].max()),
        "diff_min": float((q[:, 1] - q[:, 0]).min()),
        "diff_max": float((q[:, 1] - q[:, 0]).max()),
        "overestimation_ratio_center": float(center_max / theoretical_inf),
        "pct_grid_over_theoretical_bound": pct_over,
        "has_overestimation": bool(center_max > theoretical_inf or pct_over > 0.0),
    }


def inspect_gif(path):
    """Open a saved GIF and return its stored format, dimensions, frame count, and duration."""
    from PIL import Image

    with Image.open(path) as im:
        n_frames = int(getattr(im, "n_frames", 1))
        size = tuple(im.size)
        fmt = im.format
        durations = []
        for idx in range(n_frames):
            im.seek(idx)
            durations.append(int(im.info.get("duration", 0)))
    return {
        "path": path,
        "format": fmt,
        "size": size,
        "gif_frames": n_frames,
        "total_duration_ms": int(sum(durations)),
    }


def record_episode_gif(q_network, path="results/videos/cartpole_agent.gif",
                       seed=7, max_steps=500, fps=30, return_info=False):
    """Record one deterministic greedy episode as an animated GIF.

    Saves every genuine environment frame and then re-opens the saved GIF to
    verify the exact stored frame count (`Image.open(path).n_frames`). Note
    that Pillow's GIF encoder losslessly coalesces pixel-identical consecutive
    frames by summing their frame durations, so `gif_frames <= episode_steps`
    while total playback duration covers the full episode.

    Returns `gif_frames` (int) by default, or a metadata dict when
    `return_info=True`.
    """
    import gymnasium as gym
    from PIL import Image

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    try:
        state, _ = env.reset(seed=seed)
        frames = []
        episode_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated) and len(frames) < max_steps:
            frames.append(env.render())
            action = q_network.act(state, epsilon=0.0)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)
    finally:
        env.close()

    if not frames:
        raise RuntimeError("No frames were captured while recording episode GIF.")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    images = [Image.fromarray(f) for f in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )

    verified = inspect_gif(path)
    info = {
        "path": path,
        "seed": int(seed),
        "episode_steps": len(frames),
        "episode_reward": float(episode_reward),
        "gif_frames": verified["gif_frames"],
        "total_duration_ms": verified["total_duration_ms"],
        "fps": int(fps),
    }
    logger.info(
        "Saved %s (%d episode steps -> %d stored GIF frames, %.1f s playback)",
        path,
        info["episode_steps"],
        info["gif_frames"],
        info["total_duration_ms"] / 1000.0,
    )
    return info if return_info else info["gif_frames"]


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    return path


def plot_buffer_comparison(buffer_results, path=None, show=False):
    ordered = sorted(buffer_results, key=lambda r: r["config"]["buffer_capacity"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    colors = ["#c44e52", "#4c72b0", "#2ca02c"]
    for idx, r in enumerate(ordered):
        cap = r["config"]["buffer_capacity"]
        val = r["validation"]
        axes[0].plot(
            [v["episode"] for v in val],
            [v["mean"] for v in val],
            "o-",
            linewidth=2,
            color=colors[idx % len(colors)],
            label=f"capacity = {cap:,}",
        )
    axes[0].axhline(195, color="r", linestyle="--", linewidth=1.1, label="threshold (195)")
    axes[0].axhline(475, color="grey", linestyle=":", linewidth=1.1, label="solved (475)")
    axes[0].set_xlabel("Training episode")
    axes[0].set_ylabel("Mean validation return")
    axes[0].set_title("Validation curve by replay buffer capacity")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    labels = [f"{r['config']['buffer_capacity']:,}" for r in ordered]
    means = [r["evaluation"]["mean"] for r in ordered]
    stds = [r["evaluation"]["std"] for r in ordered]
    axes[1].bar(labels, means, yerr=stds, capsize=6, color=colors[:len(ordered)], alpha=0.9)
    axes[1].axhline(500, color="grey", linestyle=":", linewidth=1.1, label="500-step cap")
    axes[1].set_xlabel("Replay buffer capacity")
    axes[1].set_ylabel("100-episode greedy eval return")
    axes[1].set_title("Final greedy evaluation by buffer capacity")
    axes[1].set_ylim(0, 560)
    for i, (m, s) in enumerate(zip(means, stds)):
        axes[1].text(i, min(535, m + s + 12), f"{m:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].legend(fontsize=8.5, loc="lower right")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_architecture_comparison(arch_results, path=None, show=False):
    order = ["Shallow", "Deep", "Wide"]
    by_name = {r["config"]["arch"]: r for r in arch_results}
    ordered = [by_name[n] for n in order if n in by_name]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    colors = ["#4c72b0", "#dd8452", "#2ca02c"]
    for idx, r in enumerate(ordered):
        name = r["config"]["arch"]
        val = r["validation"]
        axes[0].plot(
            [v["episode"] for v in val],
            [v["mean"] for v in val],
            "o-",
            linewidth=2,
            color=colors[idx % len(colors)],
            label=name,
        )
    axes[0].axhline(195, color="r", linestyle="--", linewidth=1.1, label="threshold (195)")
    axes[0].axhline(475, color="grey", linestyle=":", linewidth=1.1, label="solved (475)")
    axes[0].set_xlabel("Training episode")
    axes[0].set_ylabel("Mean validation return")
    axes[0].set_title("Validation curve by network architecture")
    axes[0].set_ylim(0, 565)
    axes[0].legend(fontsize=8.0, loc="lower right", ncol=2)
    axes[0].grid(alpha=0.25)

    names = [r["config"]["arch"] for r in ordered]
    means = [r["evaluation"]["mean"] for r in ordered]
    stds = [r["evaluation"]["std"] for r in ordered]
    axes[1].bar(names, means, yerr=stds, capsize=6, color=colors[:len(ordered)], alpha=0.9)
    axes[1].axhline(500, color="grey", linestyle=":", linewidth=1.1, label="500-step cap")
    axes[1].set_xlabel("Architecture")
    axes[1].set_ylabel("100-episode greedy eval return")
    axes[1].set_title("Final greedy evaluation by architecture")
    axes[1].set_ylim(0, 560)
    for i, (m, s) in enumerate(zip(means, stds)):
        axes[1].text(i, min(535, m + s + 12), f"{m:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].legend(fontsize=8.5, loc="lower right")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_target_update_comparison(tuf1_result, tuf10_result, path=None, show=False):
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for r, marker, label, color in [
        (tuf10_result, "o-", "target update every 10 episodes", "#c44e52"),
        (tuf1_result, "s-", "target update every 1 episode", "#2ca02c"),
    ]:
        val = r["validation"]
        ax.plot(
            [v["episode"] for v in val],
            [v["mean"] for v in val],
            marker,
            linewidth=2,
            color=color,
            label=label,
        )
    ax.axhline(195, color="r", linestyle="--", linewidth=1.1, label="brief threshold (195)")
    ax.axhline(475, color="grey", linestyle=":", linewidth=1.1, label="CartPole-v1 solved (475)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Mean validation return")
    ax.set_title("Controlled comparison: target-network refresh interval (600 episodes each)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_sweep_heatmap(sweep_results, path=None, show=False):
    """3x3 heatmap of 100-episode greedy evaluation return over (lr, hidden_dim)."""
    lrs = sorted({r["config"]["lr"] for r in sweep_results}, reverse=True)
    hds = sorted({r["config"]["hidden_dim"] for r in sweep_results})
    grid = np.zeros((len(lrs), len(hds)), dtype=float)
    lookup = {(r["config"]["lr"], r["config"]["hidden_dim"]): r["evaluation"]["mean"] for r in sweep_results}
    for i, lr in enumerate(lrs):
        for j, hd in enumerate(hds):
            grid[i, j] = lookup.get((lr, hd), np.nan)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    im = ax.imshow(grid, cmap="viridis", aspect="auto", vmin=0, vmax=500)
    ax.set_xticks(range(len(hds)))
    ax.set_xticklabels([str(h) for h in hds])
    ax.set_yticks(range(len(lrs)))
    ax.set_yticklabels([f"{lr:g}" for lr in lrs])
    for i in range(len(lrs)):
        for j in range(len(hds)):
            val = grid[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white" if val < 320 else "black")
    ax.set_xlabel("Hidden dimension")
    ax.set_ylabel("Learning rate")
    ax.set_title("Hyperparameter sweep: 100-episode greedy evaluation (200 training episodes)")
    fig.colorbar(im, ax=ax, label="Mean return")
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_exploration_comparison(exp_results, path=None, show=False):
    """Compare fast, balanced, and slow epsilon-decay schedules."""
    ordered = sorted(exp_results, key=lambda r: r["config"]["epsilon_decay"])
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    colors = ["#c44e52", "#2ca02c", "#4c72b0"]

    for idx, r in enumerate(ordered):
        decay = r["config"]["epsilon_decay"]
        tag = (
            f"Fast (decay={decay})" if decay < 100
            else (f"Balanced (decay={decay})" if decay <= 300 else f"Slow (decay={decay})")
        )
        color = colors[idx % len(colors)]

        eps = np.asarray(r["epsilons"], dtype=float)
        axes[0].plot(np.arange(len(eps)), eps, linewidth=2.0, color=color, label=tag)

        val = r["validation"]
        axes[1].plot(
            [v["episode"] for v in val],
            [v["mean"] for v in val],
            "o-",
            linewidth=2.0,
            color=color,
            label=tag,
        )

    axes[0].set_title("Epsilon Decay Schedules")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Epsilon")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].axhline(195, color="r", linestyle="--", linewidth=1.0, label="threshold (195)")
    axes[1].axhline(475, color="grey", linestyle=":", linewidth=1.0, label="solved (475)")
    axes[1].set_title("Validation Curves by Decay Speed")
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("Mean Validation Return")
    axes[1].set_ylim(0, 560)
    axes[1].legend(fontsize=8.0, loc="lower right")
    axes[1].grid(alpha=0.25)

    labels = [f"decay={r['config']['epsilon_decay']}" for r in ordered]
    means = [r["evaluation"]["mean"] for r in ordered]
    stds = [r["evaluation"]["std"] for r in ordered]
    solved = [r["evaluation"]["solved_500"] for r in ordered]
    axes[2].bar(labels, means, yerr=stds, capsize=6, color=colors[:len(ordered)], alpha=0.9)
    axes[2].axhline(500, color="grey", linestyle=":", linewidth=1.0, label="500-step cap")
    axes[2].set_title("Final 100-Episode Greedy Evaluation")
    axes[2].set_xlabel("Epsilon Decay Constant")
    axes[2].set_ylabel("Mean Return")
    axes[2].set_ylim(0, 625)
    for i, (m, s, sol) in enumerate(zip(means, stds, solved)):
        axes[2].text(
            i,
            min(555, m + s + 12),
            f"{m:.1f}\n({sol}/100)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[2].legend(fontsize=8.5, loc="lower right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Experiment 5: Exploration vs. Exploitation (Epsilon Decay Analysis)", fontsize=12.5)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_grid27_heatmap(records, buffer_capacity, metric="best_val", path=None, show=False):
    """3x3 validation heatmap over (lr, hidden_dim) for one replay buffer capacity."""
    subset = [r for r in records if int(r["buffer_capacity"]) == int(buffer_capacity)]
    lrs = sorted({float(r["lr"]) for r in subset}, reverse=True)
    hds = sorted({int(r["hidden_dim"]) for r in subset})
    grid = np.full((len(lrs), len(hds)), np.nan, dtype=float)
    lookup = {(float(r["lr"]), int(r["hidden_dim"])): float(r[metric]) for r in subset}
    for i, lr in enumerate(lrs):
        for j, hd in enumerate(hds):
            grid[i, j] = lookup.get((lr, hd), np.nan)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    im = ax.imshow(grid, cmap="viridis", aspect="auto", vmin=0, vmax=500)
    ax.set_xticks(range(len(hds)))
    ax.set_xticklabels([str(h) for h in hds])
    ax.set_yticks(range(len(lrs)))
    ax.set_yticklabels([f"{lr:g}" for lr in lrs])
    for i in range(len(lrs)):
        for j in range(len(hds)):
            val = grid[i, j]
            if not np.isnan(val):
                ax.text(
                    j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white" if val < 320 else "black",
                )
    ax.set_xlabel("Hidden dimension")
    ax.set_ylabel("Learning rate")
    ax.set_title(f"27-Grid Validation Performance (buffer_capacity = {int(buffer_capacity):,})")
    fig.colorbar(im, ax=ax, label="Best validation reward")
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_grid27_overview(records, metric="best_val", path=None, show=False):
    """Side-by-side 3x3 validation heatmaps across all three replay buffer capacities."""
    buffers = sorted({int(r["buffer_capacity"]) for r in records})
    lrs = sorted({float(r["lr"]) for r in records}, reverse=True)
    hds = sorted({int(r["hidden_dim"]) for r in records})

    fig, axes = plt.subplots(1, len(buffers), figsize=(5.2 * len(buffers), 4.1), sharey=True)
    if len(buffers) == 1:
        axes = [axes]

    last_im = None
    for ax, cap in zip(axes, buffers):
        subset = [r for r in records if int(r["buffer_capacity"]) == cap]
        lookup = {(float(r["lr"]), int(r["hidden_dim"])): float(r[metric]) for r in subset}
        grid = np.full((len(lrs), len(hds)), np.nan, dtype=float)
        for i, lr in enumerate(lrs):
            for j, hd in enumerate(hds):
                grid[i, j] = lookup.get((lr, hd), np.nan)

        last_im = ax.imshow(grid, cmap="viridis", aspect="auto", vmin=0, vmax=500)
        ax.set_xticks(range(len(hds)))
        ax.set_xticklabels([str(h) for h in hds])
        ax.set_yticks(range(len(lrs)))
        ax.set_yticklabels([f"{lr:g}" for lr in lrs])
        for i in range(len(lrs)):
            for j in range(len(hds)):
                val = grid[i, j]
                if not np.isnan(val):
                    ax.text(
                        j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=10, fontweight="bold",
                        color="white" if val < 320 else "black",
                    )
        ax.set_xlabel("Hidden dimension")
        ax.set_title(f"Buffer = {cap:,}")
    axes[0].set_ylabel("Learning rate")

    fig.suptitle("Full 27-Configuration Grid: Best Validation Reward (200 Episodes)", fontsize=12.5)
    fig.subplots_adjust(right=0.90, wspace=0.14, top=0.84)
    if last_im is not None:
        cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.68])
        fig.colorbar(last_im, cax=cbar_ax, label="Best validation reward")
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved %s", path)
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig
