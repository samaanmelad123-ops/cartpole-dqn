"""Unit tests for architecture-aware DQN model saving and loading."""

import numpy as np
import torch

from cartpole_dqn import build_network, load_model, save_model, set_seed


def test_save_and_load_preserves_predictions(tmp_path):
    set_seed(7)
    probe = torch.as_tensor(
        np.array([[0.05, -0.1, 0.02, 0.3], [-0.4, 0.2, -0.05, -0.1]], dtype=np.float32)
    )

    for arch in ("Shallow", "Deep", "Wide"):
        model = build_network(arch, state_dim=4, action_dim=2, hidden_dim=128)
        model.eval()
        ckpt_path = str(tmp_path / f"{arch.lower()}_model.pth")
        save_model(model, history=None, path=ckpt_path)

        loaded, ckpt = load_model(ckpt_path)
        assert type(loaded) is type(model)
        assert ckpt["arch"] == arch
        assert torch.allclose(model(probe), loaded(probe))
