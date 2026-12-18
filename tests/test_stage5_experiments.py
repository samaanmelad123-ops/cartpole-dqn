"""Stage 5 automated tests: All 5 controlled experiments, raw JSON integrity, and comparison plots."""

import csv
import json
import os

from cartpole_dqn import (
    DEFAULT_VAL_SEEDS,
    build_network,
    plot_architecture_comparison,
    plot_buffer_comparison,
    plot_exploration_comparison,
    plot_sweep_heatmap,
    plot_target_update_comparison,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.path.join(ROOT, "results", "jobs")


def _load(name):
    path = os.path.join(JOBS_DIR, name)
    assert os.path.exists(path), f"Missing required experiment result: {path}"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert tuple(data["config"]["val_seeds"]) == DEFAULT_VAL_SEEDS
    assert data["evaluation"]["episodes"] == 100
    assert data["best_val"] is not None
    return data


def test_hyperparameter_sweep_artifacts(tmp_path):
    results = []
    for lr in ("0.01", "0.001", "0.0001"):
        for hd in ("64", "128", "256"):
            r = _load(f"sweep_lr{lr}_h{hd}.json")
            assert r["episodes"] == 200
            results.append(r)
    assert len(results) == 9
    out = tmp_path / "sweep_heatmap.png"
    plot_sweep_heatmap(results, path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 3000


def test_replay_buffer_comparison_artifacts(tmp_path):
    results = [_load(f"buffer_{cap}.json") for cap in (1000, 10000, 50000)]
    caps = [r["config"]["buffer_capacity"] for r in results]
    assert caps == [1000, 10000, 50000]
    assert all(r["total_steps"] > 10000 for r in results)
    out = tmp_path / "buffer_comparison.png"
    plot_buffer_comparison(results, path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 3000


def test_architecture_comparison_artifacts(tmp_path):
    results = [_load(f"arch_{name}.json") for name in ("Shallow", "Deep", "Wide")]
    assert [r["config"]["arch"] for r in results] == ["Shallow", "Deep", "Wide"]
    assert all(r["episodes"] == 500 for r in results)

    params = {
        name: sum(p.numel() for p in build_network(name, 4, 2, 128).parameters())
        for name in ("Shallow", "Deep", "Wide")
    }
    assert params == {"Shallow": 17410, "Deep": 42562, "Wide": 3586}

    out = tmp_path / "arch_comparison.png"
    plot_architecture_comparison(results, path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 3000


def test_target_update_comparison_artifacts(tmp_path):
    tuf1 = _load("main.json")
    tuf10 = _load("tuf_10.json")
    assert tuf1["config"]["target_update_freq"] == 1
    assert tuf10["config"]["target_update_freq"] == 10
    assert tuf1["episodes"] == tuf10["episodes"] == 600
    assert tuf1["config"]["lr"] == tuf10["config"]["lr"]
    assert tuf1["config"]["seed"] == tuf10["config"]["seed"]

    out = tmp_path / "tuf_comparison.png"
    plot_target_update_comparison(tuf1, tuf10, path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 3000


def test_exploration_exploitation_artifacts(tmp_path):
    results = [_load(f"eps_decay_{d}.json") for d in (30, 200, 800)]
    decays = [r["config"]["epsilon_decay"] for r in results]
    assert decays == [30, 200, 800]
    assert results[0]["final_epsilon"] < results[1]["final_epsilon"] < results[2]["final_epsilon"]

    out = tmp_path / "exploration_comparison.png"
    plot_exploration_comparison(results, path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 3000


def test_grid27_artifacts_integrity():
    grid_dir = os.path.join(ROOT, "results", "grid27")
    summary_json = os.path.join(grid_dir, "summary.json")
    summary_csv = os.path.join(grid_dir, "summary.csv")
    assert os.path.exists(summary_json), f"Missing {summary_json}"
    assert os.path.exists(summary_csv), f"Missing {summary_csv}"

    with open(summary_json, encoding="utf-8") as f:
        summary = json.load(f)
    with open(summary_csv, encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    records = summary["records"]
    assert summary["complete"] is True
    assert len(records) == 27
    assert len(csv_rows) == 27

    keys = {(float(r["lr"]), int(r["hidden_dim"]), int(r["buffer_capacity"])) for r in records}
    assert len(keys) == 27
    assert {int(r["buffer_capacity"]) for r in records} == {1000, 10000, 50000}
    assert {float(r["lr"]) for r in records} == {0.01, 0.001, 0.0001}
    assert {int(r["hidden_dim"]) for r in records} == {64, 128, 256}

    for rec, row in zip(records, csv_rows):
        assert rec["id"] == row["id"]
        assert abs(float(rec["best_val"]) - float(row["best_val"])) < 1e-6
        assert rec["episodes"] == 200
        assert rec["convergence_episode"] is None or rec["convergence_episode"] > 0

    for cap in (1000, 10000, 50000):
        hm = os.path.join(grid_dir, "plots", f"grid27_heatmap_buffer_{cap}.png")
        assert os.path.exists(hm) and os.path.getsize(hm) > 3000
