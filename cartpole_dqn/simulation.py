"""Real-time CartPole-v1 simulation controller connected to a trained DQN checkpoint.

This module drives the Live Simulation page of the Streamlit dashboard and is
independently testable without launching a browser. Every frame and state
vector comes directly from a live Gymnasium `CartPole-v1` environment controlled
by the loaded PyTorch Q-network using the greedy policy (epsilon = 0.0).
"""

import base64
import io
import math
import threading

import gymnasium as gym
import numpy as np
from PIL import Image

from .logging_utils import get_logger
from .utils import load_model

logger = get_logger("simulation")

ACTION_LABELS = {
    0: "Push Left (0)",
    1: "Push Right (1)",
}

STATUS_LABELS = {
    "idle": "Ready",
    "running": "Running",
    "paused": "Paused",
    "episode_done": "Episode Finished",
}


def encode_frame_jpeg_b64(frame, quality=85):
    """Encode a real Gymnasium RGB frame (H, W, 3) uint8 into a base64 JPEG URI.

    Inline data URIs avoid per-frame HTTP media fetches in Streamlit fragments,
    eliminating white flash/flicker during continuous live simulation.
    """
    if frame is None:
        return None
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii")


class LiveCartPoleSimulation:
    """Thread-safe real-time simulation controller for trained CartPole-v1 DQN."""

    def __init__(self, model_path="results/cartpole_dqn.pth", base_seed=7, auto_advance=False):
        self.model_path = model_path
        self.base_seed = int(base_seed)
        self.auto_advance = bool(auto_advance)
        self._lock = threading.RLock()

        self.q_network, self.checkpoint = load_model(model_path)
        self.q_network.eval()

        self.env = gym.make("CartPole-v1", render_mode="rgb_array")
        self.status = "idle"
        self.episode = 1
        self.step_count = 0
        self.current_reward = 0.0
        self.episode_reward = 0.0
        self.last_action = None
        self.last_q_values = None
        self.state = None
        self.frame = None
        self.terminated = False
        self.truncated = False
        self.completed_episodes = []
        self.trajectory = []
        self._closed = False

        with self._lock:
            self._reset_current_episode(seed=self.base_seed)
        logger.info(
            "Simulation initialized | model=%s | arch=%s | base_seed=%d",
            self.model_path,
            self.checkpoint.get("arch"),
            self.base_seed,
        )

    def _ensure_open(self):
        if self._closed or self.env is None:
            self.env = gym.make("CartPole-v1", render_mode="rgb_array")
            self._closed = False

    def _reset_current_episode(self, seed=None):
        self._ensure_open()
        ep_seed = self.base_seed + (self.episode - 1) if seed is None else int(seed)
        self.current_seed = ep_seed
        obs, _ = self.env.reset(seed=ep_seed)
        self.state = np.asarray(obs, dtype=np.float32)
        self.step_count = 0
        self.current_reward = 0.0
        self.episode_reward = 0.0
        self.last_action = None
        q_vals = self.q_network.q_values(self.state).numpy()
        self.last_q_values = (float(q_vals[0]), float(q_vals[1]))
        self.terminated = False
        self.truncated = False
        self.frame = self.env.render()
        self.trajectory = [self._make_telemetry_point(action=None, reward=0.0)]

    def _make_telemetry_point(self, action, reward):
        x, x_dot, theta, theta_dot = [float(v) for v in self.state]
        q_left, q_right = self.last_q_values if self.last_q_values is not None else (0.0, 0.0)
        return {
            "step": int(self.step_count),
            "cart_position": x,
            "cart_velocity": x_dot,
            "pole_angle_rad": theta,
            "pole_angle_deg": float(math.degrees(theta)),
            "pole_angular_velocity": theta_dot,
            "action": action,
            "action_label": ACTION_LABELS.get(action, "None"),
            "q_left": q_left,
            "q_right": q_right,
            "reward": float(reward),
            "cumulative_reward": float(self.episode_reward),
        }

    def start(self, seed=None):
        with self._lock:
            if seed is not None:
                self.base_seed = int(seed)
                self.episode = 1
                self.completed_episodes = []
                self._reset_current_episode(seed=self.base_seed)
            elif self.status == "episode_done":
                self.episode += 1
                self._reset_current_episode()
            self.status = "running"
            logger.info("Simulation started | episode=%d | seed=%d", self.episode, self.current_seed)
            return self.get_snapshot()

    def pause(self):
        with self._lock:
            if self.status == "running":
                self.status = "paused"
                logger.info(
                    "Simulation paused | episode=%d | step=%d | total_reward=%.1f",
                    self.episode,
                    self.step_count,
                    self.episode_reward,
                )
            return self.get_snapshot()

    def resume(self):
        with self._lock:
            if self.status == "episode_done":
                self.episode += 1
                self._reset_current_episode()
            self.status = "running"
            logger.info("Simulation resumed | episode=%d | step=%d", self.episode, self.step_count)
            return self.get_snapshot()

    def reset(self, seed=None):
        with self._lock:
            if seed is not None:
                self.base_seed = int(seed)
            self.episode = 1
            self.completed_episodes = []
            self._reset_current_episode(seed=self.base_seed)
            self.status = "idle"
            logger.info("Simulation reset | episode=1 | seed=%d", self.current_seed)
            return self.get_snapshot()

    def next_episode(self):
        with self._lock:
            was_running = self.status == "running"
            self.episode += 1
            self._reset_current_episode()
            self.status = "running" if was_running else "paused"
            logger.info(
                "Simulation advanced to episode %d (seed=%d, status=%s)",
                self.episode,
                self.current_seed,
                self.status,
            )
            return self.get_snapshot()

    def step(self):
        """Advance the live CartPole environment by one greedy DQN step (epsilon = 0.0)."""
        with self._lock:
            if self.terminated or self.truncated:
                if self.auto_advance:
                    self.episode += 1
                    self._reset_current_episode()
                else:
                    self.status = "episode_done"
                    return self.get_snapshot()

            q_vals = self.q_network.q_values(self.state).numpy()
            action = int(np.argmax(q_vals))  # Strict greedy policy (epsilon = 0.0)

            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            self.state = np.asarray(next_obs, dtype=np.float32)
            self.step_count += 1
            self.current_reward = float(reward)
            self.episode_reward += float(reward)
            self.last_action = action
            self.last_q_values = (float(q_vals[0]), float(q_vals[1]))
            self.terminated = bool(terminated)
            self.truncated = bool(truncated)
            self.frame = self.env.render()
            self.trajectory.append(self._make_telemetry_point(action=action, reward=reward))

            if self.terminated or self.truncated:
                outcome = "Solved (500-step cap)" if self.truncated else "Terminated (pole/cart limit)"
                self.completed_episodes.append({
                    "Episode": int(self.episode),
                    "Seed": int(self.current_seed),
                    "Steps": int(self.step_count),
                    "Total Reward": float(self.episode_reward),
                    "Outcome": outcome,
                })
                logger.info(
                    "Simulation episode %d finished | steps=%d | total_reward=%.1f | outcome=%s",
                    self.episode,
                    self.step_count,
                    self.episode_reward,
                    outcome,
                )
                if self.auto_advance:
                    self.episode += 1
                    self._reset_current_episode()
                else:
                    self.status = "episode_done"

            return self.get_snapshot()

    def step_many(self, n_steps=1):
        with self._lock:
            snap = self.get_snapshot()
            for _ in range(max(1, int(n_steps))):
                if self.status != "running":
                    break
                snap = self.step()
                if self.status == "episode_done":
                    break
            return snap

    def get_snapshot(self):
        with self._lock:
            x, x_dot, theta, theta_dot = [float(v) for v in self.state]
            q_left, q_right = self.last_q_values if self.last_q_values is not None else (0.0, 0.0)
            return {
                "status": self.status,
                "status_label": STATUS_LABELS.get(self.status, self.status),
                "episode": int(self.episode),
                "seed": int(self.current_seed),
                "step": int(self.step_count),
                "current_reward": float(self.current_reward),
                "total_reward": float(self.episode_reward),
                "episode_reward": float(self.episode_reward),
                "action": self.last_action,
                "action_label": ACTION_LABELS.get(self.last_action, "Waiting"),
                "q_left": q_left,
                "q_right": q_right,
                "cart_position": x,
                "cart_velocity": x_dot,
                "pole_angle_rad": theta,
                "pole_angle_deg": float(math.degrees(theta)),
                "pole_angular_velocity": theta_dot,
                "terminated": self.terminated,
                "truncated": self.truncated,
                "frame": self.frame,
                "completed_episodes": list(self.completed_episodes),
                "trajectory": list(self.trajectory),
            }

    def close(self):
        with self._lock:
            if not self._closed and self.env is not None:
                self.env.close()
                self.env = None
                self._closed = True
                logger.info("Simulation environment closed cleanly")
