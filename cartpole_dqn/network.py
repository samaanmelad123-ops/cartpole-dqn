"""Q-network architectures for CartPole-v1.

A Q-network maps a continuous 4D state vector to one estimated action value
Q(s, a) per discrete action, representing expected discounted return when
taking action `a` in state `s` and following the greedy policy thereafter.
Because CartPole states are continuous, a neural network replaces a Q-table.
"""

import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    """Default two-hidden-layer MLP: state_dim -> hidden_dim -> hidden_dim -> action_dim."""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),  # Linear output: Q-values are unbounded
        )

    def forward(self, x):
        """Map states of shape (batch, state_dim) to Q-values of shape (batch, action_dim)."""
        return self.network(x)

    @torch.no_grad()
    def q_values(self, state):
        """Return Q-values for a single state without tracking gradients."""
        # Add and remove a batch dimension for single-state inference.
        state_tensor = torch.as_tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)
        return self.forward(state_tensor).squeeze(0)

    def act(self, state, epsilon=0.0):
        """Select an action using an epsilon-greedy policy.

        Explores uniformly at random with probability `epsilon`, and exploits
        argmax_a Q(s, a) otherwise. Setting `epsilon=0.0` yields pure greedy
        behavior for validation and evaluation.
        """
        if np.random.random() < epsilon:
            return int(np.random.randint(self.network[-1].out_features))
        return int(self.q_values(state).argmax().item())


class DeepDQN(DQN):
    """Deeper MLP variant with hidden layers 256 -> 128 -> 64."""

    def __init__(self, state_dim, action_dim, hidden_dim=256):
        # Bypass DQN.__init__ to build a custom four-layer stack directly.
        nn.Module.__init__(self)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )


class WideDQN(DQN):
    """Single-hidden-layer wide MLP variant with 512 hidden units."""

    def __init__(self, state_dim, action_dim, hidden_dim=512):
        # Bypass DQN.__init__ to build a custom single-hidden-layer stack.
        nn.Module.__init__(self)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )


ARCHITECTURES = {
    "Shallow": DQN,
    "Deep": DeepDQN,
    "Wide": WideDQN,
}


def build_network(arch, state_dim, action_dim, hidden_dim=128):
    """Instantiate a Q-network from a registered name ('Shallow', 'Deep', 'Wide') or class."""
    if isinstance(arch, str):
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {arch!r}; choose from {list(ARCHITECTURES)}")
        cls = ARCHITECTURES[arch]
    else:
        cls = arch
    # DeepDQN and WideDQN ignore hidden_dim because their layer widths are fixed.
    return cls(state_dim, action_dim, hidden_dim)


def infer_network_metadata(q_network):
    """Infer architecture name and layer dimensions from a network for checkpoint saving."""
    if isinstance(q_network, DeepDQN):
        arch = "Deep"
    elif isinstance(q_network, WideDQN):
        arch = "Wide"
    else:
        arch = "Shallow"

    linear_layers = [m for m in q_network.network if isinstance(m, nn.Linear)]
    if not linear_layers:
        return {
            "arch": arch,
            "state_dim": 4,
            "action_dim": 2,
            "hidden_dim": 128,
            "hidden_dims": [128, 128],
        }

    state_dim = int(linear_layers[0].in_features)
    action_dim = int(linear_layers[-1].out_features)
    hidden_dims = [int(layer.out_features) for layer in linear_layers[:-1]]
    hidden_dim = hidden_dims[0] if hidden_dims else 128
    return {
        "arch": arch,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "hidden_dim": hidden_dim,
        "hidden_dims": hidden_dims,
    }
