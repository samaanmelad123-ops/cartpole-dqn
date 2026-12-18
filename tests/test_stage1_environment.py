"""Stage 1 automated tests: Environment setup, random agent, state analysis, and dynamics visuals."""

import gymnasium as gym
import numpy as np
from PIL import Image

from cartpole_dqn import (
    STATE_VARIABLE_DESCRIPTIONS,
    capture_environment_dynamics,
    collect_state_statistics,
    evaluate_random_baseline,
    inspect_environment,
    plot_environment_dynamics,
    plot_random_rewards_histogram,
    run_random_agent,
)


def test_environment_initialization():
    env = gym.make("CartPole-v1")
    try:
        obs, info = env.reset(seed=0)
        assert obs.shape == (4,)
        assert isinstance(info, dict)
        assert env.spec.max_episode_steps == 500
    finally:
        env.close()


def test_state_and_action_dimensions():
    spec = inspect_environment(seed=0, log_output=False)
    assert spec["observation_space_shape"] == (4,)
    assert spec["action_space_size"] == 2
    assert spec["max_episode_steps"] == 500
    assert len(spec["initial_observation"]) == 4
    assert len(STATE_VARIABLE_DESCRIPTIONS) == 4


def test_inspect_environment_parameters():
    spec = inspect_environment(seed=42, log_output=True)
    assert np.isclose(spec["obs_low"][0], -4.8)
    assert np.isclose(spec["obs_high"][0], 4.8)
    assert np.isclose(spec["obs_high"][2], 0.41887903, atol=1e-4)
    assert spec["reward_per_step"] == 1.0


def test_random_agent_execution():
    rewards = run_random_agent(episodes=5, seed=1)
    assert len(rewards) == 5
    assert all(r >= 1.0 for r in rewards)


def test_random_agent_reward_recording():
    summary = evaluate_random_baseline(episodes=20, seed=1000, log_summary=False)
    assert summary["episodes"] == 20
    assert len(summary["rewards"]) == 20
    assert np.isclose(summary["mean"], np.mean(summary["rewards"]))
    assert summary["min"] <= summary["median"] <= summary["max"]
    summary2 = evaluate_random_baseline(episodes=20, seed=1000, log_summary=False)
    assert summary["rewards"] == summary2["rewards"]


def test_state_statistics_collection():
    stats = collect_state_statistics(episodes=10, seed=1000)
    assert stats["n_transitions"] > 0
    assert len(stats["rows"]) == 4
    assert len(stats["state_min"]) == 4
    assert len(stats["state_max"]) == 4


def test_random_histogram_generation(tmp_path):
    out = tmp_path / "random_hist.png"
    rewards = run_random_agent(episodes=15, seed=1000)
    plot_random_rewards_histogram(rewards, path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 1000
    with Image.open(out) as im:
        assert im.size[0] > 100 and im.size[1] > 100


def test_environment_dynamics_visualization(tmp_path):
    dyn = capture_environment_dynamics(seed=1000, max_steps=50)
    assert dyn["steps"] >= 1
    assert len(dyn["frames"]) == dyn["steps"] + 1
    assert dyn["frames"][0].shape == (400, 600, 3)

    out = tmp_path / "env_dynamics.png"
    plot_environment_dynamics(seed=1000, path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 5000


def test_environment_proper_close():
    env = gym.make("CartPole-v1")
    rewards = run_random_agent(env=env, episodes=3, seed=5)
    assert len(rewards) == 3
    # Verify run_random_agent does not close a caller-owned environment.
    env.close()
