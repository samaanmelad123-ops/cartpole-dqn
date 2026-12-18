"""Unit tests for the circular experience replay buffer."""

import numpy as np
import pytest

from cartpole_dqn import ReplayBuffer, set_seed


def test_replay_buffer_stores_and_caps_capacity():
    buf = ReplayBuffer(capacity=5)
    assert len(buf) == 0

    for i in range(8):
        state = np.array([float(i), 0.0, 0.0, 0.0], dtype=np.float32)
        next_state = np.array([float(i + 1), 0.0, 0.0, 0.0], dtype=np.float32)
        buf.push(state, i % 2, 1.0, next_state, False)

    assert len(buf) == 5
    stored_ids = sorted(int(entry[0][0]) for entry in buf.buffer)
    assert stored_ids == [3, 4, 5, 6, 7]


def test_replay_buffer_sample_shapes_dtypes_and_bounds():
    set_seed(42)
    buf = ReplayBuffer(capacity=32)
    for i in range(20):
        s = np.array([i * 0.1, -0.1, 0.02, 0.05], dtype=np.float32)
        buf.push(s, i % 2, 1.0, s + 0.01, i == 19)

    states, actions, rewards, next_states, dones = buf.sample(8)
    assert states.shape == (8, 4) and states.dtype == np.float32
    assert actions.shape == (8,) and actions.dtype == np.int64
    assert rewards.shape == (8,) and rewards.dtype == np.float32
    assert next_states.shape == (8, 4) and next_states.dtype == np.float32
    assert dones.shape == (8,) and dones.dtype == np.float32

    with pytest.raises(ValueError):
        buf.sample(21)
