"""Dashboard & real-time CartPole simulation automated tests."""

import base64
import io
import os

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from cartpole_dqn import DEFAULT_EVAL_SEED, LiveCartPoleSimulation, evaluate_agent
from cartpole_dqn.dashboard_data import (
    DEFAULT_MODEL_PATH,
    inspect_model_checkpoint,
    load_experiment_groups,
    load_training_log,
)
from cartpole_dqn.simulation import encode_frame_jpeg_b64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASHBOARD_PATH = os.path.join(ROOT, "dashboard.py")


def test_dashboard_data_loading():
    log = load_training_log()
    assert log["episodes"] == 600
    assert log["best_val"] == 500.0
    assert log["evaluation"]["mean"] == 500.0

    groups = load_experiment_groups()
    assert groups["main"] is not None
    assert groups["tuf_10"] is not None
    assert len(groups["sweep"]) == 9
    assert len(groups["buffer"]) == 3
    assert len(groups["arch"]) == 3
    assert len(groups["exploration"]) == 3


def test_dashboard_model_loading_and_evaluation():
    info = inspect_model_checkpoint(DEFAULT_MODEL_PATH)
    assert info["arch"] == "Shallow"
    assert info["total_parameters"] == 17410
    assert info["best_val"] == 500.0

    ev = evaluate_agent(info["network"], episodes=10, seed=DEFAULT_EVAL_SEED)
    assert ev["mean"] == 500.0
    assert ev["solved_500"] == 10


def test_live_simulation_controller_and_frame_changes():
    sim = LiveCartPoleSimulation(model_path=DEFAULT_MODEL_PATH, base_seed=7, auto_advance=False)
    try:
        init = sim.get_snapshot()
        assert init["status"] == "idle"
        assert init["status_label"] == "Ready"
        assert init["episode"] == 1
        assert init["step"] == 0
        assert init["current_reward"] == 0.0
        assert init["total_reward"] == 0.0
        assert init["frame"].shape == (400, 600, 3)
        assert init["frame"].dtype == np.uint8

        frame0 = init["frame"].copy()
        b64_0 = encode_frame_jpeg_b64(frame0)
        decoded = Image.open(io.BytesIO(base64.b64decode(b64_0)))
        assert decoded.size == (600, 400)

        sim.start()
        assert sim.status == "running"
        pixel_diffs = []
        prev_frame = frame0
        for _ in range(20):
            state_before = sim.state.copy()
            expected_action = sim.q_network.act(state_before, epsilon=0.0)
            snap = sim.step()
            assert snap["action"] == expected_action
            assert snap["current_reward"] == 1.0
            assert snap["frame"].shape == (400, 600, 3)
            pixel_diffs.append(int(np.count_nonzero(snap["frame"] != prev_frame)))
            prev_frame = snap["frame"].copy()

        assert sim.step_count == 20
        assert sim.episode_reward == 20.0
        assert not np.array_equal(frame0, sim.frame)
        assert max(pixel_diffs) > 100
        assert encode_frame_jpeg_b64(sim.frame) != b64_0

        sim.pause()
        assert sim.status == "paused"
        paused_step = sim.step_count
        paused_state = sim.state.copy()
        paused_frame = sim.frame.copy()
        sim.step_many(5)
        assert sim.step_count == paused_step
        assert np.array_equal(sim.state, paused_state)
        assert np.array_equal(sim.frame, paused_frame)

        sim.resume()
        assert sim.status == "running"
        sim.step_many(5)
        assert sim.step_count == paused_step + 5

        sim.next_episode()
        assert sim.episode == 2
        assert sim.step_count == 0
        assert sim.episode_reward == 0.0

        sim.reset(seed=11)
        assert sim.episode == 1
        assert sim.current_seed == 11
        assert sim.step_count == 0
        assert sim.total_reward if hasattr(sim, "total_reward") else sim.episode_reward == 0.0
        assert sim.status == "idle"
    finally:
        sim.close()


def test_continuous_full_episode_without_crash():
    sim = LiveCartPoleSimulation(model_path=DEFAULT_MODEL_PATH, base_seed=7, auto_advance=False)
    try:
        sim.start()
        ticks = 0
        while sim.status == "running" and ticks < 300:
            snap = sim.step_many(n_steps=5)
            ticks += 1
        assert sim.status == "episode_done"
        assert snap["status_label"] == "Episode Finished"
        assert snap["step"] == 500
        assert snap["total_reward"] == 500.0
        assert len(snap["completed_episodes"]) == 1
    finally:
        sim.close()


def test_dashboard_startup_and_all_8_pages():
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Overview page raised exception: {at.exception}"
    assert len(at.sidebar.radio) == 1

    pages = list(at.sidebar.radio[0].options)
    assert pages == [
        "Overview",
        "Environment",
        "Training",
        "Model Evaluation",
        "Live Simulation",
        "Experiment Comparison",
        "Model Information",
        "Documentation",
    ]
    for p in pages:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"Page '{p}' raised exception: {at.exception}"

    at.sidebar.radio[0].set_value("Model Information").run()
    verify_btns = [b for b in at.button if b.key == "verify_roundtrip_btn"]
    assert len(verify_btns) == 1
    verify_btns[0].click().run()
    assert not at.exception
    assert any("VERIFIED PASS" in s.value for s in at.success)

    if "live_sim" in at.session_state and at.session_state["live_sim"] is not None:
        at.session_state["live_sim"].close()


def test_dashboard_live_simulation_ui_controls_and_rgb_stream():
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Live Simulation").run()
    assert not at.exception

    sim = at.session_state["live_sim"]
    assert sim is not None
    assert sim.status == "idle"
    md_before = "\n".join(m.value for m in at.markdown)
    assert "data:image/jpeg;base64," in md_before
    frame_initial = sim.frame.copy()

    start_btn = [b for b in at.button if b.key == "sim_btn_start"][0]
    start_btn.click().run()
    assert not at.exception
    assert sim.status == "running"
    assert sim.step_count > 0
    md_running = "\n".join(m.value for m in at.markdown)
    assert "data:image/jpeg;base64," in md_running
    assert md_running != md_before
    sim.step_many(10)
    assert not np.array_equal(frame_initial, sim.frame)

    pause_btn = [b for b in at.button if b.key == "sim_btn_pause"][0]
    pause_btn.click().run()
    assert not at.exception
    assert sim.status == "paused"
    paused_step = sim.step_count

    resume_btn = [b for b in at.button if b.key == "sim_btn_resume"][0]
    resume_btn.click().run()
    assert not at.exception
    assert sim.status == "running"
    assert sim.step_count > paused_step

    next_btn = [b for b in at.button if b.key == "sim_btn_next"][0]
    next_btn.click().run()
    assert not at.exception
    assert sim.episode == 2

    reset_btn = [b for b in at.button if b.key == "sim_btn_reset"][0]
    reset_btn.click().run()
    assert not at.exception
    assert sim.episode == 1
    assert sim.status == "idle"
    assert sim.step_count == 0

    sim.close()
