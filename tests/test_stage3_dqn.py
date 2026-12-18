"""Stage 3 automated tests: Bellman update, gradients, target sync, training, validation, checkpoints, seed split."""

import logging

import gymnasium as gym
import numpy as np
import pytest
import torch

from cartpole_dqn import (
    DEFAULT_EVAL_SEED,
    DEFAULT_VAL_SEEDS,
    DQN,
    DQNTrainer,
    ReplayBuffer,
    assert_disjoint_seeds,
    set_seed,
    train_batch,
    train_dqn,
    validate_agent,
)


def _filled_buffer(n=128):
    buf = ReplayBuffer(500)
    env = gym.make("CartPole-v1")
    try:
        env.action_space.seed(0)
        s, _ = env.reset(seed=0)
        for _ in range(n):
            a = env.action_space.sample()
            ns, r, te, tr, _ = env.step(a)
            buf.push(s, a, r, ns, te or tr)
            s = ns
            if te or tr:
                s, _ = env.reset()
    finally:
        env.close()
    return buf


def test_bellman_update_and_loss():
    set_seed(7)
    # Deterministic single-transition batch to verify exact Bellman MSE value
    buf = ReplayBuffer(10)
    s = np.array([0.1, -0.2, 0.05, 0.01], dtype=np.float32)
    ns = np.array([0.12, -0.1, 0.04, 0.02], dtype=np.float32)
    buf.push(s, 1, 1.0, ns, False)

    q_net = DQN(4, 2, hidden_dim=32)
    target_net = DQN(4, 2, hidden_dim=32)
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=1e-3)

    with torch.no_grad():
        cur_q = q_net(torch.as_tensor(s).unsqueeze(0))[0, 1].item()
        next_max = target_net(torch.as_tensor(ns).unsqueeze(0)).max().item()
        expected_target = 1.0 + 0.99 * next_max
        expected_td = abs(expected_target - cur_q)
        expected_mse = (expected_target - cur_q) ** 2

    loss, mean_td = train_batch(q_net, target_net, opt, buf, batch_size=1, gamma=0.99, loss_type="mse")
    assert np.isclose(loss, expected_mse, rtol=1e-4)
    assert np.isclose(mean_td, expected_td, rtol=1e-4)


def test_gradient_update_and_clipping():
    set_seed(42)
    buf = _filled_buffer(128)
    q_net = DQN(4, 2, hidden_dim=64)
    target_net = DQN(4, 2, hidden_dim=64)
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=1e-3)

    before_q = [p.detach().clone() for p in q_net.parameters()]
    before_t = [p.detach().clone() for p in target_net.parameters()]

    first_loss, _ = train_batch(q_net, target_net, opt, buf, batch_size=64, gamma=0.99)
    for _ in range(40):
        last_loss, _ = train_batch(q_net, target_net, opt, buf, batch_size=64, gamma=0.99)

    # Online weights must update while frozen target weights remain unchanged.
    assert any(not torch.allclose(a, b) for a, b in zip(before_q, q_net.parameters()))
    assert all(torch.allclose(a, b) for a, b in zip(before_t, target_net.parameters()))
    assert last_loss < first_loss


def test_target_network_synchronization():
    set_seed(42)
    env = gym.make("CartPole-v1")
    trainer = DQNTrainer(
        env, episodes=6, hidden_dim=32, buffer_capacity=500, batch_size=16,
        target_update_freq=3, seed=42, val_every=0, verbose=False,
    )
    try:
        # Episode 0 (0 % 3 == 0): target syncs immediately after the episode.
        trainer.train(n_episodes=1)
        for p_q, p_t in zip(trainer.q_network.parameters(), trainer.target_network.parameters()):
            assert torch.allclose(p_q, p_t)

        # Episodes 1..2: online weights diverge from frozen target once updates occur.
        trainer.train(n_episodes=2)
        if len(trainer.replay_buffer) >= trainer.batch_size:
            diverged = any(
                not torch.allclose(p_q, p_t)
                for p_q, p_t in zip(trainer.q_network.parameters(), trainer.target_network.parameters())
            )
            assert diverged

        # Episode 3 (3 % 3 == 0): target syncs again.
        trainer.train(n_episodes=1)
        for p_q, p_t in zip(trainer.q_network.parameters(), trainer.target_network.parameters()):
            assert torch.allclose(p_q, p_t)
    finally:
        trainer.close()
        env.close()


def test_training_execution():
    set_seed(11)
    env = gym.make("CartPole-v1")
    try:
        q_net, hist = train_dqn(
            env, episodes=8, hidden_dim=32, buffer_capacity=500, batch_size=16,
            target_update_freq=1, seed=11, val_every=4, val_episodes=2, verbose=False,
        )
        assert isinstance(q_net, DQN)
        assert len(hist["training_rewards"]) == 8
        assert len(hist["episode_losses"]) == 8
        assert len(hist["epsilons"]) == 8
        assert hist["epsilons"][0] > hist["epsilons"][-1]
        assert len(hist["validation"]) >= 2
        assert hist["best_val"] is not None
        assert hist["selected_checkpoint"] == "best_val"
    finally:
        env.close()


def test_validation_execution():
    set_seed(0)
    env = gym.make("CartPole-v1")
    try:
        q_net = DQN(4, 2, hidden_dim=32)
        before = [p.detach().clone() for p in q_net.parameters()]
        mean1, std1 = validate_agent(env, q_net, episodes=3, seeds=DEFAULT_VAL_SEEDS)
        mean2, std2 = validate_agent(env, q_net, episodes=3, seeds=DEFAULT_VAL_SEEDS)
        assert mean1 == mean2 and std1 == std2
        # Validation must be strictly read-only
        assert all(torch.allclose(a, b) for a, b in zip(before, q_net.parameters()))
    finally:
        env.close()


def test_checkpoint_save_load_and_best_selection(tmp_path):
    ckpt_path = str(tmp_path / "trainer_ckpt.pth")

    env1 = gym.make("CartPole-v1")
    t1 = DQNTrainer(
        env1, episodes=6, hidden_dim=32, buffer_capacity=500, batch_size=16,
        target_update_freq=1, seed=99, val_every=3, val_episodes=2, verbose=False,
    )
    try:
        h1 = t1.train()
    finally:
        t1.close()
        env1.close()

    # Resuming after episode 3 with saved RNG states must match the uninterrupted run bit-for-bit.
    env2 = gym.make("CartPole-v1")
    t2 = DQNTrainer(
        env2, episodes=6, hidden_dim=32, buffer_capacity=500, batch_size=16,
        target_update_freq=1, seed=99, val_every=3, val_episodes=2, verbose=False,
    )
    try:
        t2.train(n_episodes=3)
        t2.save_checkpoint(ckpt_path)
    finally:
        t2.close()
        env2.close()

    env3 = gym.make("CartPole-v1")
    t3 = DQNTrainer.load_checkpoint(ckpt_path, env=env3, verbose=False)
    try:
        h3 = t3.train()
        assert h3["training_rewards"] == h1["training_rewards"]
        assert t3.best_state_dict is not None
        t3.use_best_network()
        assert t3.history["selected_checkpoint"] == "best_val"
    finally:
        t3.close()
        env3.close()


def test_train_val_test_seed_separation():
    assert_disjoint_seeds(
        train_seed=42, train_episodes=600,
        val_seeds=DEFAULT_VAL_SEEDS,
        eval_seed=DEFAULT_EVAL_SEED, eval_episodes=100,
    )
    with pytest.raises(ValueError):
        assert_disjoint_seeds(train_seed=42, train_episodes=200, val_seeds=(100, 101))
    with pytest.raises(ValueError):
        assert_disjoint_seeds(train_seed=12300, train_episodes=100, val_seeds=DEFAULT_VAL_SEEDS)
    with pytest.raises(ValueError):
        assert_disjoint_seeds(train_seed=42, train_episodes=10, val_seeds=(12345, 12346))


def test_structured_logging_output(caplog):
    env = gym.make("CartPole-v1")
    trainer = DQNTrainer(
        env, episodes=3, hidden_dim=32, buffer_capacity=200, batch_size=16,
        target_update_freq=1, seed=42, val_every=2, val_episodes=1, verbose=True,
    )
    logger = logging.getLogger("cartpole_dqn")
    orig_prop = logger.propagate
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="cartpole_dqn"):
            trainer.train()
        joined = "\n".join(caplog.messages)
        assert "Training started" in joined
        assert "Training completed" in joined
        assert "ma20" in joined
        assert "best_val" in joined
    finally:
        logger.propagate = orig_prop
        trainer.close()
        env.close()
