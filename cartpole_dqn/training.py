"""DQN learning algorithm: Bellman update, training loop, validation, and evaluation.

Core components:
    train_batch : one Bellman gradient step on a random mini-batch from replay memory
    DQNTrainer  : stateful trainer managing networks, optimizer, replay buffer, and checkpoints
    train_dqn   : convenience wrapper that trains a DQNTrainer and returns (q_network, history)

The online Q-network minimizes squared temporal-difference (TD) error against the
Bellman optimality target `r + gamma * max_a' Q_target(s', a')`, where `Q_target`
is a frozen copy synchronized periodically to prevent moving-target instability.
"""

import random
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .logging_utils import get_logger, progress_bar
from .network import build_network
from .replay_buffer import ReplayBuffer

logger = get_logger("training")

# Disjoint seed ranges to prevent leakage between splits:
#   - Training: [seed, seed + episodes) (e.g., 42..641 for 600 episodes)
#   - Validation: 50000..50004 (held-out greedy model selection)
#   - Final evaluation: [12345, 12345 + 100) = 12345..12444 (unseen test set)
DEFAULT_VAL_SEEDS = (50000, 50001, 50002, 50003, 50004)
DEFAULT_EVAL_SEED = 12345
DEFAULT_EVAL_EPISODES = 100


def assert_disjoint_seeds(
    train_seed,
    train_episodes,
    val_seeds,
    eval_seed=DEFAULT_EVAL_SEED,
    eval_episodes=DEFAULT_EVAL_EPISODES,
):
    """Verify training, validation, and evaluation seed sets never overlap.

    Raises ValueError if any seed appears in more than one split.
    """
    val_set = set(val_seeds) if val_seeds is not None else set()
    eval_set = (
        set(range(eval_seed, eval_seed + eval_episodes))
        if eval_seed is not None and eval_episodes and eval_episodes > 0
        else set()
    )

    if val_set and eval_set:
        overlap = sorted(val_set & eval_set)
        if overlap:
            raise ValueError(
                f"Validation seeds overlap final evaluation seeds: {overlap[:10]}"
            )

    if train_seed is None or train_episodes <= 0:
        return

    train_set = set(range(train_seed, train_seed + train_episodes))

    if val_set:
        overlap = sorted(train_set & val_set)
        if overlap:
            raise ValueError(
                f"Training seeds [{train_seed}..{train_seed + train_episodes - 1}] "
                f"overlap validation seeds {sorted(val_set)}: colliding seeds {overlap[:10]}"
            )

    if eval_set:
        overlap = sorted(train_set & eval_set)
        if overlap:
            raise ValueError(
                f"Training seeds [{train_seed}..{train_seed + train_episodes - 1}] "
                f"overlap final evaluation seeds [{eval_seed}..{eval_seed + eval_episodes - 1}]: "
                f"colliding seeds {overlap[:10]}"
            )


def train_batch(q_network, target_network, optimizer, replay_buffer,
                batch_size=64, gamma=0.99, loss_type="mse"):
    """Sample a mini-batch, compute Bellman TD targets, and take one gradient step.

    Returns (loss_value, mean_absolute_td_error), where TD error (target - current Q)
    tracks reward prediction error throughout training.
    """
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    # Reshape actions, rewards, and dones to (batch, 1) to align with gather() and Bellman targets.
    states = torch.as_tensor(states, dtype=torch.float32)
    actions = torch.as_tensor(actions, dtype=torch.int64).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(1)
    next_states = torch.as_tensor(next_states, dtype=torch.float32)
    dones = torch.as_tensor(dones, dtype=torch.float32).unsqueeze(1)

    # Gather Q(s, a) predicted by the online network for the executed actions.
    current_q = q_network(states).gather(1, actions)

    # Bellman optimality target: r + gamma * (1 - done) * max_a' Q_target(s', a').
    # Evaluated without gradients so the frozen target network acts as a fixed regression target.
    with torch.no_grad():
        next_q = target_network(next_states).max(dim=1, keepdim=True)[0]
        target_q = rewards + gamma * next_q * (1.0 - dones)

    td_error = target_q - current_q
    if loss_type == "huber":
        # Huber loss is quadratic for small TD errors and linear for large outliers,
        # preventing extreme targets from dominating gradient updates.
        loss = nn.SmoothL1Loss()(current_q, target_q)
    else:
        loss = nn.MSELoss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    # Clip global gradient norm for stability against large TD-error spikes.
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), 1.0)
    optimizer.step()

    return loss.item(), td_error.abs().mean().item()


def train_episode(
    env,
    q_network,
    target_network,
    optimizer,
    replay_buffer,
    batch_size=64,
    gamma=0.99,
    epsilon=None,
    start_step=0,
    loss_type="mse",
    seed=None,
    return_info=False,
):
    """Run one training episode with experience replay updates.

    When `epsilon` is None, applies linear decay `max(0.01, 1.0 - step / 1000.0)`
    using an explicit running step counter.
    """
    state, _ = env.reset(seed=seed)
    episode_reward = 0.0
    terminated = truncated = False
    step = int(start_step)
    losses = []

    while not (terminated or truncated):
        eps = float(epsilon) if epsilon is not None else max(0.01, 1.0 - (step / 1000.0))
        action = q_network.act(state, eps)
        next_state, reward, terminated, truncated, _ = env.step(action)
        replay_buffer.push(state, action, reward, next_state, terminated or truncated)

        if len(replay_buffer) >= batch_size:
            loss, _ = train_batch(
                q_network,
                target_network,
                optimizer,
                replay_buffer,
                batch_size,
                gamma,
                loss_type=loss_type,
            )
            losses.append(loss)

        state = next_state
        episode_reward += float(reward)
        step += 1

    if return_info:
        return episode_reward, {
            "steps": step - int(start_step),
            "end_step": step,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "updates": len(losses),
        }
    return episode_reward


def validate_agent(env, q_network, episodes=10, render=False, seeds=None):
    """Run read-only greedy validation (epsilon = 0) and return (mean_reward, std_reward).

    Used periodically during training for model selection on fixed held-out
    `seeds` without updating weights or writing to the replay buffer.
    """
    rewards = []
    for episode in range(episodes):
        seed = None if seeds is None else seeds[episode % len(seeds)]
        state, _ = env.reset(seed=seed)
        episode_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = q_network.act(state, epsilon=0.0)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            if render and episode == 0:
                env.render()
        rewards.append(episode_reward)
    return float(np.mean(rewards)), float(np.std(rewards))


def evaluate_agent(q_network, episodes=DEFAULT_EVAL_EPISODES,
                   seed=DEFAULT_EVAL_SEED, render_mode=None, log_results=False):
    """Run final greedy evaluation (epsilon = 0) on unseen test episodes.

    Unlike periodic validation, this runs once after training on a separate
    disjoint seed range and reports mean, std, min, max, median, 500-step
    solves, success rate, and raw episode returns.
    """
    env = gym.make("CartPole-v1", render_mode=render_mode)
    rewards = []
    try:
        for i in range(episodes):
            state, _ = env.reset(seed=seed + i)
            total = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action = q_network.act(state, epsilon=0.0)
                state, reward, terminated, truncated, _ = env.step(action)
                total += reward
            rewards.append(total)
    finally:
        env.close()
    rewards = np.array(rewards, dtype=np.float64)
    solved_500 = int((rewards >= 500).sum())
    success_rate = 100.0 * solved_500 / max(episodes, 1)
    result = {
        "episodes": episodes,
        "mean": float(rewards.mean()),
        "std": float(rewards.std()),
        "min": float(rewards.min()),
        "max": float(rewards.max()),
        "median": float(np.median(rewards)),
        "solved_500": solved_500,
        "success_rate": float(success_rate),
        "returns": rewards.tolist(),
    }
    if log_results:
        logger.info(
            "Evaluation (%d greedy eps, seed=%d): mean %.1f +- %.1f | min %.0f | median %.0f | max %.0f | solved %d/%d (%.1f%%)",
            episodes, seed, result["mean"], result["std"],
            result["min"], result["median"], result["max"],
            solved_500, episodes, success_rate,
        )
    return result


class DQNTrainer:
    """Stateful DQN trainer supporting incremental execution and deterministic checkpointing."""

    def __init__(self, env, episodes=500, hidden_dim=128, lr=1e-3,
                 buffer_capacity=10000, batch_size=64, gamma=0.99,
                 target_update_freq=1, epsilon_start=1.0, epsilon_end=0.01,
                 epsilon_decay=200, arch="Shallow", seed=None,
                 val_every=50, val_episodes=5, val_seeds=DEFAULT_VAL_SEEDS,
                 eval_env=None, verbose=True, log_every=50, loss_type="mse",
                 bootstrap_on_truncation=False, eval_seed=DEFAULT_EVAL_SEED,
                 eval_episodes=DEFAULT_EVAL_EPISODES):
        self.env = env
        self.val_seeds = tuple(val_seeds) if val_seeds is not None else ()
        self.eval_seed = eval_seed
        self.eval_episodes = eval_episodes
        self.bootstrap_on_truncation = bool(bootstrap_on_truncation)

        assert_disjoint_seeds(
            train_seed=seed,
            train_episodes=episodes,
            val_seeds=self.val_seeds if val_every else (),
            eval_seed=eval_seed,
            eval_episodes=eval_episodes,
        )

        self.config = {
            "episodes": episodes, "hidden_dim": hidden_dim, "lr": lr,
            "buffer_capacity": buffer_capacity, "batch_size": batch_size,
            "gamma": gamma, "target_update_freq": target_update_freq,
            "epsilon_start": epsilon_start, "epsilon_end": epsilon_end,
            "epsilon_decay": epsilon_decay, "arch": arch, "seed": seed,
            "val_every": val_every, "val_episodes": val_episodes,
            "val_seeds": list(self.val_seeds),
            "loss_type": loss_type,
            "bootstrap_on_truncation": self.bootstrap_on_truncation,
        }
        self.episodes = episodes
        self.batch_size = batch_size
        self.gamma = gamma
        # Episode interval between target network synchronizations. As episodes grow
        # toward 500 steps, a 10-episode lag causes severe target staleness and Q-value
        # drift, so refreshing every episode (1) is used by default.
        self.target_update_freq = target_update_freq
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.val_every = val_every
        self.val_episodes = val_episodes
        self.seed = seed
        self.verbose = verbose
        self.log_every = log_every
        self.loss_type = loss_type

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.state_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.n

        # Maintain an online Q-network for gradient updates and a frozen target copy
        # synchronized periodically to stabilize Bellman bootstrap targets.
        self.q_network = build_network(arch, self.state_dim, self.action_dim, hidden_dim)
        self.target_network = build_network(arch, self.state_dim, self.action_dim, hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        self._owns_eval_env = eval_env is None
        self.eval_env = eval_env if eval_env is not None else gym.make("CartPole-v1")

        self.episode = 0
        # Track both best-on-validation weights and final-episode weights so late-stage
        # policy oscillations do not overwrite the strongest checkpoint.
        self.best_val = float("-inf")
        self.best_episode = None
        self.best_state_dict = None
        self.final_state_dict = None
        self.global_step = 0
        self.history = {
            "training_rewards": [],
            "episode_steps": [],
            "episode_losses": [],
            "episode_td_error": [],
            "epsilons": [],
            "validation": [],
            "best_val": None,
            "best_episode": None,
            "selected_checkpoint": "final",
            "config": self.config,
        }
        self.wall_time_s = 0.0

    def close(self):
        """Close the internal validation environment if owned by this trainer."""
        if self._owns_eval_env and self.eval_env is not None:
            self.eval_env.close()
            self.eval_env = None

    def _run_episode(self, episode):
        """Run one episode with exponential epsilon-greedy exploration and replay updates."""
        # Exponentially decay epsilon from exploration (epsilon_start) to exploitation (epsilon_end).
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-episode / self.epsilon_decay)

        state, _ = self.env.reset(seed=None if self.seed is None else self.seed + episode)
        episode_reward = 0.0
        episode_steps = 0
        terminated = truncated = False
        losses, td_errors = [], []

        while not (terminated or truncated):
            action = self.q_network.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            # Both `terminated` (pole/cart failure) and `truncated` (500-step cap) end the
            # episode loop. For the Bellman bootstrap mask (1 - done):
            #   - bootstrap_on_truncation=False (default): treat both as terminal for
            #     stable 500-step convergence.
            #   - bootstrap_on_truncation=True: mask only true failures (`terminated`) so
            #     value continues bootstrapping across the artificial time limit.
            bootstrap_done = (
                bool(terminated)
                if self.bootstrap_on_truncation
                else bool(terminated or truncated)
            )

            self.replay_buffer.push(state, action, reward, next_state, bootstrap_done)
            state = next_state
            episode_reward += reward
            episode_steps += 1
            self.global_step += 1

            if len(self.replay_buffer) >= self.batch_size:
                loss, td_error = train_batch(
                    self.q_network, self.target_network, self.optimizer,
                    self.replay_buffer, self.batch_size, self.gamma, self.loss_type)
                losses.append(loss)
                td_errors.append(td_error)

        # Synchronize frozen target network weights every `target_update_freq` episodes.
        if episode % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        self.history["training_rewards"].append(episode_reward)
        self.history["episode_steps"].append(episode_steps)
        self.history["episode_losses"].append(float(np.mean(losses)) if losses else 0.0)
        self.history["episode_td_error"].append(float(np.mean(td_errors)) if td_errors else 0.0)
        self.history["epsilons"].append(float(epsilon))
        return episode_reward, epsilon

    def train(self, n_episodes=None, show_progress=False, progress_callback=None):
        """Train up to `n_episodes` additional episodes (default: all remaining)."""
        stop = self.episodes if n_episodes is None else min(self.episodes, self.episode + n_episodes)
        assert_disjoint_seeds(
            train_seed=self.seed,
            train_episodes=max(self.episodes, stop),
            val_seeds=self.val_seeds if self.val_every else (),
            eval_seed=self.eval_seed,
            eval_episodes=self.eval_episodes,
        )
        self.q_network.train()
        start_time = time.time()
        n_to_run = max(0, stop - self.episode)

        if self.verbose and self.episode == 0 and n_to_run > 0:
            logger.info(
                "Training started | arch=%s hidden=%s lr=%g buffer=%d target_update=%d eps_decay=%s episodes=%d seed=%s",
                self.config["arch"],
                self.config["hidden_dim"],
                self.config["lr"],
                self.config["buffer_capacity"],
                self.target_update_freq,
                self.epsilon_decay,
                self.episodes,
                self.seed,
            )

        ep_iter = range(self.episode, stop)
        pbar = progress_bar(
            ep_iter,
            desc="Training DQN",
            total=n_to_run,
            disable=not show_progress,
            leave=False,
        )

        for _ in pbar:
            episode = self.episode
            reward, epsilon = self._run_episode(episode)
            rewards_so_far = self.history["training_rewards"]
            avg_reward = float(np.mean(rewards_so_far))
            ma20 = float(np.mean(rewards_so_far[-20:]))
            ep_loss = self.history["episode_losses"][-1]
            elapsed = self.wall_time_s + (time.time() - start_time)

            # Periodic greedy validation on held-out seeds for best-model checkpoint selection.
            val_mean = None
            val_std = None
            if self.val_every and (episode % self.val_every == 0 or episode == self.episodes - 1):
                val_mean, val_std = validate_agent(
                    self.eval_env, self.q_network, episodes=self.val_episodes,
                    seeds=self.val_seeds)
                self.history["validation"].append(
                    {"episode": episode, "mean": val_mean, "std": val_std})
                if val_mean > self.best_val:
                    self.best_val = val_mean
                    self.best_episode = episode
                    self.best_state_dict = {k: v.detach().clone()
                                            for k, v in self.q_network.state_dict().items()}
                if self.verbose:
                    logger.info(
                        "Episode %4d/%d | reward %6.1f | avg %6.1f | ma20 %6.1f | "
                        "val %6.1f +- %5.1f | best_val %6.1f | eps %.3f | loss %.4f | elapsed %.1fs",
                        episode, self.episodes, reward, avg_reward, ma20,
                        val_mean, val_std, self.best_val, epsilon, ep_loss, elapsed,
                    )
            elif self.verbose and self.log_every and episode % self.log_every == 0:
                best_str = f"{self.best_val:.1f}" if self.best_val > float("-inf") else "n/a"
                logger.info(
                    "Episode %4d/%d | reward %6.1f | avg %6.1f | ma20 %6.1f | "
                    "best_val %s | eps %.3f | loss %.4f | elapsed %.1fs",
                    episode, self.episodes, reward, avg_reward, ma20,
                    best_str, epsilon, ep_loss, elapsed,
                )

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(
                    rew=f"{reward:.0f}",
                    ma20=f"{ma20:.1f}",
                    eps=f"{epsilon:.2f}",
                    loss=f"{ep_loss:.3f}",
                )

            if progress_callback is not None:
                progress_callback({
                    "episode": episode + 1,
                    "total_episodes": self.episodes,
                    "reward": float(reward),
                    "avg_reward": avg_reward,
                    "ma20": ma20,
                    "epsilon": float(epsilon),
                    "loss": float(ep_loss),
                    "val_mean": val_mean,
                    "val_std": val_std,
                    "best_val": self.best_val if self.best_val > float("-inf") else None,
                    "best_episode": self.best_episode,
                    "elapsed_s": elapsed,
                })

            self.episode += 1

        self.wall_time_s += time.time() - start_time
        self.final_state_dict = {
            k: v.detach().clone() for k, v in self.q_network.state_dict().items()
        }
        self.history["wall_time_s"] = self.wall_time_s
        self.history["total_steps"] = self.global_step
        self.history["best_val"] = self.best_val if self.best_val > float("-inf") else None
        self.history["best_episode"] = self.best_episode
        self.history["selected_checkpoint"] = "final"
        self.q_network.eval()

        if self.verbose and self.episode >= self.episodes:
            best_val_str = (
                f"{self.best_val:.1f} (ep {self.best_episode})"
                if self.best_val > float("-inf")
                else "n/a"
            )
            logger.info(
                "Training completed | episodes=%d | steps=%d | best_val=%s | elapsed=%.1fs",
                self.episode, self.global_step, best_val_str, self.wall_time_s,
            )
        return self.history

    def use_best_network(self):
        """Load the best-on-validation weights into the online network."""
        if self.best_state_dict is not None:
            self.q_network.load_state_dict(self.best_state_dict)
            self.q_network.eval()
            self.history["selected_checkpoint"] = "best_val"
        return self.q_network

    def use_final_network(self):
        """Load the final-episode weights into the online network."""
        if self.final_state_dict is not None:
            self.q_network.load_state_dict(self.final_state_dict)
            self.q_network.eval()
            self.history["selected_checkpoint"] = "final"
        return self.q_network

    def save_checkpoint(self, path):
        """Save full trainer and RNG state so resumed runs stay deterministic."""
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.save({
            "config": self.config,
            "episode": self.episode,
            "global_step": self.global_step,
            "wall_time_s": self.wall_time_s,
            "model_state_dict": self.q_network.state_dict(),
            "target_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "buffer": self.replay_buffer.buffer,
            "buffer_position": self.replay_buffer.position,
            "history": self.history,
            "best_val": self.best_val,
            "best_episode": self.best_episode,
            "best_state_dict": self.best_state_dict,
            "final_state_dict": self.final_state_dict,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": cuda_rng,
        }, path)
        return path

    @classmethod
    def load_checkpoint(cls, path, env=None, verbose=True):
        """Rebuild a trainer and restore its RNG state from save_checkpoint()."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"])
        if env is None:
            env = gym.make("CartPole-v1")
        trainer = cls(env, verbose=verbose, **cfg)
        trainer.q_network.load_state_dict(ckpt["model_state_dict"])
        trainer.target_network.load_state_dict(ckpt["target_state_dict"])
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        trainer.replay_buffer.buffer = ckpt["buffer"]
        trainer.replay_buffer.position = ckpt["buffer_position"]
        trainer.episode = ckpt["episode"]
        trainer.global_step = ckpt["global_step"]
        trainer.wall_time_s = ckpt.get("wall_time_s", 0.0)
        trainer.history = ckpt["history"]
        trainer.best_val = ckpt.get("best_val", float("-inf"))
        trainer.best_episode = ckpt.get("best_episode")
        trainer.best_state_dict = ckpt.get("best_state_dict")
        trainer.final_state_dict = ckpt.get("final_state_dict")

        # Restore RNG states after __init__ so resumed training continues the
        # exact same pseudo-random streams as an uninterrupted run.
        if ckpt.get("rng_python") is not None:
            random.setstate(ckpt["rng_python"])
        if ckpt.get("rng_numpy") is not None:
            np.random.set_state(ckpt["rng_numpy"])
        if ckpt.get("rng_torch") is not None:
            torch.set_rng_state(ckpt["rng_torch"])
        if torch.cuda.is_available() and ckpt.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        return trainer


def train_dqn(env, episodes=500, use_best=True, **kwargs):
    """Train a DQN agent and return (q_network, history).

    When `use_best=True` (default) and periodic validation ran, returns the
    best-validation checkpoint; set `use_best=False` to keep final weights.
    """
    trainer = DQNTrainer(env, episodes=episodes, **kwargs)
    try:
        history = trainer.train()
        if use_best and trainer.best_state_dict is not None:
            trainer.use_best_network()
        return trainer.q_network, history
    finally:
        trainer.close()
