"""Unit tests for DQN architectures and epsilon-greedy action selection."""

import numpy as np
import torch

from cartpole_dqn import DQN, DeepDQN, WideDQN, set_seed


def test_dqn_batch_forward_returns_two_q_values():
    batch = torch.randn(10, 4)
    for model in (DQN(4, 2, hidden_dim=128), DeepDQN(4, 2), WideDQN(4, 2)):
        q_values = model(batch)
        assert q_values.shape == (10, 2)
        assert torch.isfinite(q_values).all()


def test_dqn_greedy_and_epsilon_greedy_actions():
    set_seed(42)
    model = DQN(state_dim=4, action_dim=2, hidden_dim=128)
    state = np.array([0.02, -0.05, 0.01, 0.03], dtype=np.float32)

    greedy = model.act(state, epsilon=0.0)
    assert greedy in (0, 1)
    assert all(model.act(state, epsilon=0.0) == greedy for _ in range(20))

    eps_actions = [model.act(state, epsilon=0.5) for _ in range(50)]
    assert all(a in (0, 1) for a in eps_actions)

    random_actions = [model.act(state, epsilon=1.0) for _ in range(100)]
    assert set(random_actions) == {0, 1}
