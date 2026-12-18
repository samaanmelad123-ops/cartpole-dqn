"""Experience replay memory for Deep Q-Networks.

Experience replay stores transitions (state, action, reward, next_state, done)
in a fixed-capacity circular buffer and samples uniform random mini-batches:
  1. Data efficiency: each transition can be reused across multiple gradient steps.
  2. Training stability: random sampling breaks the strong temporal correlation
     between consecutive CartPole transitions, preventing oscillatory updates.

Once the buffer reaches `capacity`, new transitions overwrite the oldest entries.
"""

import numpy as np


class ReplayBuffer:
    """Fixed-capacity circular buffer of environment transitions."""

    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        """Store a transition, overwriting the oldest entry when full."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """Sample `batch_size` distinct transitions uniformly at random."""
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer with "
                f"only {len(self.buffer)} transitions."
            )
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[idx] for idx in indices]

        # Transpose a list of 5-tuples into five parallel column tuples.
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)
