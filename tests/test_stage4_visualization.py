"""Stage 4 automated tests: Learning curves, policy & Q-value plots, save/load consistency, GIF."""

import json
import os

import numpy as np
import torch
from PIL import Image

from cartpole_dqn import (
    build_network,
    compute_q_value_diagnostics,
    inspect_gif,
    load_model,
    plot_epsilon_decay,
    plot_policy,
    plot_q_values,
    plot_training_progress,
    record_episode_gif,
    save_model,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "results", "cartpole_dqn.pth")
LOG_PATH = os.path.join(ROOT, "results", "training_log.json")
GIF_PATH = os.path.join(ROOT, "results", "videos", "cartpole_agent.gif")


def test_learning_curve_generation(tmp_path):
    with open(LOG_PATH, encoding="utf-8") as f:
        log = json.load(f)
    p_curves = tmp_path / "curves.png"
    p_eps = tmp_path / "eps.png"
    plot_training_progress(log, path=str(p_curves), show=False)
    plot_epsilon_decay(log, path=str(p_eps), show=False)

    assert p_curves.exists() and p_curves.stat().st_size > 5000
    assert p_eps.exists() and p_eps.stat().st_size > 3000
    with Image.open(p_curves) as im:
        assert im.size[0] > 400


def test_policy_visualization(tmp_path):
    q_net, _ = load_model(MODEL_PATH)
    p_policy = tmp_path / "policy.png"
    plot_policy(q_net, path=str(p_policy), n=25, show=False)
    assert p_policy.exists() and p_policy.stat().st_size > 3000


def test_q_value_visualization_and_diagnostic(tmp_path):
    q_net, _ = load_model(MODEL_PATH)
    p_q = tmp_path / "q_values.png"
    plot_q_values(q_net, path=str(p_q), n=25, show=False)
    assert p_q.exists() and p_q.stat().st_size > 3000

    diag = compute_q_value_diagnostics(q_net, n=30, gamma=0.99)
    assert np.isclose(diag["theoretical_inf_bound"], 100.0)
    assert diag["overestimation_ratio_center"] > 1.0
    assert diag["has_overestimation"] is True
    assert diag["ql_max"] > diag["ql_min"]
    assert diag["qr_max"] > diag["qr_min"]


def test_model_save_load_prediction_consistency(tmp_path):
    probe = torch.as_tensor(
        np.array([[0.1, -0.2, 0.03, 0.4], [-1.0, 0.5, -0.1, -0.3]], dtype=np.float32)
    )

    q_net, ckpt = load_model(MODEL_PATH)
    out_main = str(tmp_path / "roundtrip_main.pth")
    save_model(q_net, {"config": ckpt.get("config", {})}, out_main)
    reloaded, r_ckpt = load_model(out_main)
    assert torch.allclose(q_net(probe), reloaded(probe))
    assert r_ckpt["arch"] == "Shallow"
    assert r_ckpt["hidden_dims"] == [128, 128]

    for arch_name in ("Shallow", "Deep", "Wide"):
        model = build_network(arch_name, 4, 2, 128)
        p = str(tmp_path / f"{arch_name}.pth")
        save_model(model, history=None, path=p)
        m_loaded, m_ckpt = load_model(p)
        assert type(m_loaded) is type(model)
        assert m_ckpt["arch"] == arch_name
        assert torch.allclose(model(probe), m_loaded(probe))


def test_gif_generation_and_verification(tmp_path):
    q_net, _ = load_model(MODEL_PATH)
    out_gif = str(tmp_path / "test_demo.gif")
    info = record_episode_gif(q_net, path=out_gif, seed=7, max_steps=60, fps=30, return_info=True)
    verified = inspect_gif(out_gif)
    assert verified["format"] == "GIF"
    assert verified["gif_frames"] == info["gif_frames"]
    assert info["episode_steps"] == 60
    assert verified["total_duration_ms"] > 0

    assert os.path.exists(GIF_PATH)
    main_meta = inspect_gif(GIF_PATH)
    assert main_meta["format"] == "GIF"
    assert main_meta["gif_frames"] > 100
