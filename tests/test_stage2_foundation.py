"""Stage 2 automated tests: ReplayBuffer, DQN network, epsilon-greedy, and basic train_episode loop."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from cartpole_dqn import DQN, DeepDQN, ReplayBuffer, WideDQN, set_seed, train_episode


def test_replay_buffer_push_and_len():
    buf = ReplayBuffer(capacity=10)
    assert len(buf) == 0
    for i in range(6):
        s = np.array([i, 0.0, 0.0, 0.0], dtype=np.float32)
        ns = np.array([i + 1, 0.0, 0.0, 0.0], dtype=np.float32)
        buf.push(s, i % 2, 1.0, ns, False)
    assert len(buf) == 6


@pytest.mark.parametrize("capacity", [5, 50, 1000])
def test_replay_buffer_circular_capacities(capacity):
    buf = ReplayBuffer(capacity=capacity)
    total_pushes = capacity + 17
    for i in range(total_pushes):
        s = np.array([float(i), 0.0, 0.0, 0.0], dtype=np.float32)
        ns = np.array([float(i + 1), 0.0, 0.0, 0.0], dtype=np.float32)
        buf.push(s, i % 2, 1.0, ns, i == total_pushes - 1)
    assert len(buf) == capacity
    stored_ids = sorted(int(item[0][0]) for item in buf.buffer)
    expected_ids = list(range(total_pushes - capacity, total_pushes))
    assert stored_ids == expected_ids


def test_replay_buffer_sampling_shapes():
    set_seed(42)
    buf = ReplayBuffer(capacity=100)
    for i in range(50):
        s = np.array([i * 0.01, -0.1, 0.02, 0.3], dtype=np.float32)
        ns = s + 0.05
        buf.push(s, i % 2, 1.0, ns, i % 10 == 0)

    states, actions, rewards, next_states, dones = buf.sample(16)
    assert states.shape == (16, 4) and states.dtype == np.float32
    assert actions.shape == (16,) and actions.dtype == np.int64
    assert rewards.shape == (16,) and rewards.dtype == np.float32
    assert next_states.shape == (16, 4) and next_states.dtype == np.float32
    assert dones.shape == (16,) and dones.dtype == np.float32

    with pytest.raises(ValueError):
        buf.sample(60)


@pytest.mark.parametrize("hidden_dim", [32, 64, 128, 256])
def test_dqn_output_shape_and_hidden_dims(hidden_dim):
    net = DQN(state_dim=4, action_dim=2, hidden_dim=hidden_dim)
    batch = torch.randn(8, 4)
    out = net(batch)
    assert out.shape == (8, 2)

    single_q = net.q_values(np.zeros(4, dtype=np.float32))
    assert single_q.shape == (2,)

    for cls in (DeepDQN, WideDQN):
        variant = cls(state_dim=4, action_dim=2)
        assert variant(batch).shape == (8, 2)


def test_epsilon_greedy_behavior():
    set_seed(123)
    net = DQN(state_dim=4, action_dim=2, hidden_dim=64)
    state = np.array([0.05, -0.1, 0.02, 0.04], dtype=np.float32)
    expected_greedy = int(net.q_values(state).argmax().item())

    greedy_actions = [net.act(state, epsilon=0.0) for _ in range(30)]
    assert all(a == expected_greedy for a in greedy_actions)

    random_actions = [net.act(state, epsilon=1.0) for _ in range(200)]
    assert set(random_actions) == {0, 1}
    frac_right = sum(random_actions) / len(random_actions)
    assert 0.30 < frac_right < 0.70


def test_train_episode_basic_loop():
    set_seed(42)
    env = gym.make("CartPole-v1")
    try:
        q_net = DQN(4, 2, hidden_dim=64)
        target_net = DQN(4, 2, hidden_dim=64)
        target_net.load_state_dict(q_net.state_dict())
        optimizer = torch.optim.Adam(q_net.parameters(), lr=1e-3)
        replay = ReplayBuffer(500)

        step = 0
        total_updates = 0
        for ep in range(6):
            reward, info = train_episode(
                env, q_net, target_net, optimizer, replay,
                batch_size=32, gamma=0.99, start_step=step, seed=10 + ep, return_info=True
            )
            assert reward >= 1.0
            assert info["steps"] >= 1
            step = info["end_step"]
            total_updates += info["updates"]

        assert len(replay) > 32
        assert total_updates > 0
    finally:
        env.close()
