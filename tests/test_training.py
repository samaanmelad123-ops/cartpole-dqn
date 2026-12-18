"""Unit tests for short DQN training runs, read-only validation, and seed separation."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from cartpole_dqn import (
    DEFAULT_EVAL_SEED,
    DEFAULT_VAL_SEEDS,
    DQNTrainer,
    assert_disjoint_seeds,
    set_seed,
    validate_agent,
)


def test_short_training_run_records_finite_losses_and_rewards():
    set_seed(42)
    env = gym.make("CartPole-v1")
    trainer = DQNTrainer(
        env,
        episodes=12,
        hidden_dim=64,
        buffer_capacity=500,
        batch_size=16,
        target_update_freq=1,
        seed=42,
        val_every=6,
        val_episodes=2,
        verbose=False,
    )
    try:
        history = trainer.train()
        assert len(history["training_rewards"]) == 12
        assert len(history["episode_losses"]) == 12
        assert np.all(np.isfinite(history["episode_losses"]))
        assert all(r >= 1.0 for r in history["training_rewards"])
        assert len(history["validation"]) >= 2

        # Validation must not mutate Q-network weights or write to the replay buffer.
        weights_before = [p.detach().clone() for p in trainer.q_network.parameters()]
        buffer_len_before = len(trainer.replay_buffer)
        buffer_pos_before = trainer.replay_buffer.position
        mean_val, std_val = validate_agent(
            trainer.eval_env, trainer.q_network, episodes=3, seeds=DEFAULT_VAL_SEEDS
        )
        assert np.isfinite(mean_val) and np.isfinite(std_val)
        assert all(
            torch.allclose(a, b)
            for a, b in zip(weights_before, trainer.q_network.parameters())
        )
        assert len(trainer.replay_buffer) == buffer_len_before
        assert trainer.replay_buffer.position == buffer_pos_before
    finally:
        trainer.close()
        env.close()


def test_disjoint_train_validation_evaluation_seeds():
    assert_disjoint_seeds(
        train_seed=42,
        train_episodes=600,
        val_seeds=DEFAULT_VAL_SEEDS,
        eval_seed=DEFAULT_EVAL_SEED,
        eval_episodes=100,
    )
    with pytest.raises(ValueError):
        assert_disjoint_seeds(train_seed=42, train_episodes=100, val_seeds=(50,))
    with pytest.raises(ValueError):
        assert_disjoint_seeds(train_seed=12340, train_episodes=20, val_seeds=DEFAULT_VAL_SEEDS)
