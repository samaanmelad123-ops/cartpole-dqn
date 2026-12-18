"""Run and summarize the complete 27-configuration (3x3x3) DQN hyperparameter grid.

Grid dimensions:
    learning_rates = [1e-2, 1e-3, 1e-4]
    hidden_dims    = [64, 128, 256]
    buffer_sizes   = [1000, 10000, 50000]

Reuses existing results from `results/jobs/sweep_*.json` for `buffer_capacity=10000`
only when every hyperparameter, seed, and episode count matches exactly, and trains
all remaining configurations with identical settings (200 episodes, seed=42, batch_size=64,
gamma=0.99, target_update_freq=1, validation every 50 episodes on seeds 50000..50004).

Usage:
    python scripts/run_grid27.py --status
    python scripts/run_grid27.py
    python scripts/run_grid27.py --workers 4
    python scripts/run_grid27.py --plots-only
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from cartpole_dqn import (  # noqa: E402
    DEFAULT_EVAL_SEED,
    DEFAULT_VAL_SEEDS,
    DQNTrainer,
    evaluate_agent,
    get_logger,
    plot_grid27_heatmap,
    plot_grid27_overview,
    set_seed,
)

logger = get_logger("grid27")

RESULTS_DIR = os.path.join(ROOT, "results")
LEGACY_JOBS_DIR = os.path.join(RESULTS_DIR, "jobs")
GRID_DIR = os.path.join(RESULTS_DIR, "grid27")
GRID_JOBS_DIR = os.path.join(GRID_DIR, "jobs")
GRID_PLOTS_DIR = os.path.join(GRID_DIR, "plots")
SUMMARY_JSON = os.path.join(GRID_DIR, "summary.json")
SUMMARY_CSV = os.path.join(GRID_DIR, "summary.csv")

LEARNING_RATES = [1e-2, 1e-3, 1e-4]
HIDDEN_DIMS = [64, 128, 256]
BUFFER_SIZES = [1000, 10000, 50000]

FIXED_PROTOCOL = {
    "episodes": 200,
    "batch_size": 64,
    "gamma": 0.99,
    "target_update_freq": 1,
    "epsilon_start": 1.0,
    "epsilon_end": 0.01,
    "epsilon_decay": 200,
    "arch": "Shallow",
    "seed": 42,
    "val_every": 50,
    "val_episodes": 5,
    "val_seeds": list(DEFAULT_VAL_SEEDS),
    "loss_type": "mse",
    "bootstrap_on_truncation": False,
}

CSV_COLUMNS = [
    "id",
    "lr",
    "hidden_dim",
    "buffer_capacity",
    "episodes",
    "seed",
    "target_update_freq",
    "best_val",
    "best_episode",
    "final_val",
    "final_train_mean20",
    "convergence_episode",
    "final_epsilon",
    "wall_time_s",
    "total_steps",
    "eval_mean",
    "eval_std",
    "eval_solved_500",
    "source",
]


def build_grid_specs():
    """Generate the 27 unique (buffer_capacity, lr, hidden_dim) configurations."""
    specs = []
    for buf in BUFFER_SIZES:
        for lr in LEARNING_RATES:
            for hd in HIDDEN_DIMS:
                job_id = f"grid27_lr{lr:g}_h{hd}_b{buf}"
                specs.append({
                    "id": job_id,
                    "lr": float(lr),
                    "hidden_dim": int(hd),
                    "buffer_capacity": int(buf),
                    **FIXED_PROTOCOL,
                })
    return specs


def job_path(job_id):
    return os.path.join(GRID_JOBS_DIR, f"{job_id}.json")


def _config_matches_spec(cfg, spec):
    """Return True only when every protocol field matches the required grid cell."""
    if not isinstance(cfg, dict):
        return False
    checks = [
        int(cfg.get("episodes", -1)) == int(spec["episodes"]),
        np.isclose(float(cfg.get("lr", -1.0)), float(spec["lr"]), rtol=1e-9, atol=0.0),
        int(cfg.get("hidden_dim", -1)) == int(spec["hidden_dim"]),
        int(cfg.get("buffer_capacity", -1)) == int(spec["buffer_capacity"]),
        int(cfg.get("batch_size", -1)) == int(spec["batch_size"]),
        np.isclose(float(cfg.get("gamma", -1.0)), float(spec["gamma"]), rtol=1e-9, atol=0.0),
        int(cfg.get("target_update_freq", -1)) == int(spec["target_update_freq"]),
        np.isclose(float(cfg.get("epsilon_start", -1.0)), float(spec["epsilon_start"]), rtol=1e-9, atol=0.0),
        np.isclose(float(cfg.get("epsilon_end", -1.0)), float(spec["epsilon_end"]), rtol=1e-9, atol=0.0),
        np.isclose(float(cfg.get("epsilon_decay", -1.0)), float(spec["epsilon_decay"]), rtol=1e-9, atol=0.0),
        cfg.get("arch") == spec["arch"],
        int(cfg.get("seed", -1)) == int(spec["seed"]),
        int(cfg.get("val_every", -1)) == int(spec["val_every"]),
        int(cfg.get("val_episodes", -1)) == int(spec["val_episodes"]),
        list(cfg.get("val_seeds", [])) == list(spec["val_seeds"]),
        cfg.get("loss_type", "mse") == spec["loss_type"],
        bool(cfg.get("bootstrap_on_truncation", False)) == bool(spec["bootstrap_on_truncation"]),
    ]
    return all(checks)


def _compute_convergence_episode(rewards, threshold=195.0):
    """Return the first episode exceeding `threshold`, or None if never reached."""
    arr = np.asarray(rewards, dtype=float)
    over = np.where(arr > threshold)[0]
    return int(over[0]) if len(over) > 0 else None


def find_reusable_sweep(spec):
    """Locate an existing `results/jobs/sweep_*.json` that matches `spec` exactly."""
    if int(spec["buffer_capacity"]) != 10000:
        return None
    candidate = os.path.join(LEGACY_JOBS_DIR, f"sweep_lr{spec['lr']:g}_h{spec['hidden_dim']}.json")
    if not os.path.exists(candidate):
        return None
    with open(candidate, encoding="utf-8") as f:
        data = json.load(f)
    if not _config_matches_spec(data.get("config"), spec):
        return None
    rewards = data.get("training_rewards", [])
    if len(rewards) != int(spec["episodes"]) or data.get("best_val") is None:
        return None
    return candidate, data


def _normalize_record(spec, data, source, reused_from=None):
    """Normalize a reused or newly trained job dict into the canonical grid27 schema."""
    rewards = [float(x) for x in data["training_rewards"]]
    tail = min(20, len(rewards))
    val = data.get("validation", [])
    ev = data.get("evaluation", {})
    return {
        "id": spec["id"],
        "lr": float(spec["lr"]),
        "hidden_dim": int(spec["hidden_dim"]),
        "buffer_capacity": int(spec["buffer_capacity"]),
        "episodes": int(len(rewards)),
        "seed": int(spec["seed"]),
        "target_update_freq": int(spec["target_update_freq"]),
        "batch_size": int(spec["batch_size"]),
        "gamma": float(spec["gamma"]),
        "val_every": int(spec["val_every"]),
        "val_episodes": int(spec["val_episodes"]),
        "val_seeds": list(spec["val_seeds"]),
        "total_steps": int(data["total_steps"]),
        "wall_time_s": round(float(data["wall_time_s"]), 2),
        "best_val": float(data["best_val"]),
        "best_episode": int(data["best_episode"]) if data.get("best_episode") is not None else None,
        "selected_checkpoint": data.get("selected_checkpoint", "best_val"),
        "final_val": float(val[-1]["mean"]) if val else None,
        "final_train_mean20": round(float(np.mean(rewards[-tail:])), 2),
        "convergence_episode": _compute_convergence_episode(rewards, threshold=195.0),
        "final_epsilon": float(data["epsilons"][-1]),
        "final_loss": float(np.mean(data["episode_losses"][-tail:])),
        "source": source,
        "reused_from": reused_from,
        "config": data["config"],
        "validation": val,
        "evaluation": {
            "episodes": int(ev.get("episodes", 100)),
            "mean": float(ev["mean"]),
            "std": float(ev["std"]),
            "min": float(ev["min"]),
            "median": float(ev["median"]),
            "max": float(ev["max"]),
            "solved_500": int(ev["solved_500"]),
            "success_rate": float(ev.get("success_rate", 100.0 * ev["solved_500"] / max(ev.get("episodes", 100), 1))),
        } if ev else None,
        "training_rewards": rewards,
        "episode_losses": [float(x) for x in data["episode_losses"]],
        "epsilons": [float(x) for x in data["epsilons"]],
    }


def _save_json_atomic(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def run_single_spec(spec):
    """Train one grid cell deterministically, select best validation checkpoint, and save."""
    torch.set_num_threads(1)
    set_seed(spec["seed"])

    env = gym.make("CartPole-v1")
    trainer = DQNTrainer(
        env,
        episodes=spec["episodes"],
        hidden_dim=spec["hidden_dim"],
        lr=spec["lr"],
        buffer_capacity=spec["buffer_capacity"],
        batch_size=spec["batch_size"],
        gamma=spec["gamma"],
        target_update_freq=spec["target_update_freq"],
        epsilon_start=spec["epsilon_start"],
        epsilon_end=spec["epsilon_end"],
        epsilon_decay=spec["epsilon_decay"],
        arch=spec["arch"],
        seed=spec["seed"],
        val_every=spec["val_every"],
        val_episodes=spec["val_episodes"],
        val_seeds=spec["val_seeds"],
        verbose=False,
        loss_type=spec["loss_type"],
        bootstrap_on_truncation=spec["bootstrap_on_truncation"],
    )
    try:
        trainer.train()
        best_net = trainer.use_best_network()
        evaluation = evaluate_agent(best_net, episodes=100, seed=DEFAULT_EVAL_SEED, log_results=False)
        h = trainer.history
        raw = {
            "total_steps": trainer.global_step,
            "wall_time_s": trainer.wall_time_s,
            "best_val": trainer.best_val,
            "best_episode": trainer.best_episode,
            "selected_checkpoint": h.get("selected_checkpoint", "best_val"),
            "config": h["config"],
            "validation": h["validation"],
            "evaluation": evaluation,
            "training_rewards": h["training_rewards"],
            "episode_losses": h["episode_losses"],
            "epsilons": h["epsilons"],
        }
        record = _normalize_record(spec, raw, source="executed", reused_from=None)
        _save_json_atomic(record, job_path(spec["id"]))
        return record
    finally:
        trainer.close()
        env.close()


def _load_completed_records(specs):
    records = []
    for spec in specs:
        p = job_path(spec["id"])
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if _config_matches_spec(data.get("config"), spec):
                records.append(data)
    return records


def export_summary_and_plots(specs):
    """Write summary.json, summary.csv, and all validation heatmaps from saved job logs."""
    records = _load_completed_records(specs)
    os.makedirs(GRID_PLOTS_DIR, exist_ok=True)

    # Sort deterministically by buffer capacity, descending learning rate, ascending hidden dim.
    records.sort(key=lambda r: (int(r["buffer_capacity"]), -float(r["lr"]), int(r["hidden_dim"])))

    compact_records = []
    for r in records:
        ev = r.get("evaluation") or {}
        compact_records.append({
            "id": r["id"],
            "lr": r["lr"],
            "hidden_dim": r["hidden_dim"],
            "buffer_capacity": r["buffer_capacity"],
            "episodes": r["episodes"],
            "seed": r["seed"],
            "target_update_freq": r["target_update_freq"],
            "best_val": r["best_val"],
            "best_episode": r["best_episode"],
            "final_val": r["final_val"],
            "final_train_mean20": r["final_train_mean20"],
            "convergence_episode": r["convergence_episode"],
            "final_epsilon": round(float(r["final_epsilon"]), 4),
            "wall_time_s": r["wall_time_s"],
            "total_steps": r["total_steps"],
            "eval_mean": round(float(ev["mean"]), 2) if "mean" in ev else None,
            "eval_std": round(float(ev["std"]), 2) if "std" in ev else None,
            "eval_solved_500": int(ev["solved_500"]) if "solved_500" in ev else None,
            "source": r["source"],
            "reused_from": r.get("reused_from"),
        })

    # Select best configuration strictly using validation reward (never final test set).
    best_by_val = None
    if compact_records:
        best_by_val = max(
            compact_records,
            key=lambda r: (
                float(r["best_val"]),
                float(r["final_val"] or -1.0),
                float(r["final_train_mean20"]),
            ),
        )

    summary = {
        "protocol": FIXED_PROTOCOL,
        "grid_axes": {
            "learning_rates": LEARNING_RATES,
            "hidden_dims": HIDDEN_DIMS,
            "buffer_sizes": BUFFER_SIZES,
        },
        "total_configs": len(specs),
        "completed_configs": len(compact_records),
        "reused_configs": sum(1 for r in compact_records if r["source"] == "reused"),
        "newly_executed_configs": sum(1 for r in compact_records if r["source"] == "executed"),
        "complete": len(compact_records) == len(specs),
        "selection_criterion": "best_val",
        "best_by_validation": best_by_val,
        "records": compact_records,
    }
    _save_json_atomic(summary, SUMMARY_JSON)

    with open(SUMMARY_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in compact_records:
            writer.writerow({k: row.get(k) for k in CSV_COLUMNS})

    for buf in BUFFER_SIZES:
        buf_records = [r for r in compact_records if int(r["buffer_capacity"]) == buf]
        if len(buf_records) == len(LEARNING_RATES) * len(HIDDEN_DIMS):
            plot_grid27_heatmap(
                compact_records,
                buffer_capacity=buf,
                metric="best_val",
                path=os.path.join(GRID_PLOTS_DIR, f"grid27_heatmap_buffer_{buf}.png"),
            )

    if len(compact_records) == len(specs):
        plot_grid27_overview(
            compact_records,
            metric="best_val",
            path=os.path.join(GRID_PLOTS_DIR, "grid27_heatmaps_all.png"),
        )

    return summary


def print_status(specs):
    done_reused = 0
    done_exec = 0
    reusable_pending = 0
    todo = 0
    for spec in specs:
        p = job_path(spec["id"])
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            src = r.get("source", "executed").upper()
            if src == "REUSED":
                done_reused += 1
            else:
                done_exec += 1
            conv = str(r.get("convergence_episode"))
            print(
                f"{src:8s} {spec['id']:26s} best_val={r['best_val']:5.1f} "
                f"train20={r['final_train_mean20']:5.1f} conv={conv:>4s} "
                f"time={r['wall_time_s']:5.1f}s"
            )
        else:
            match = find_reusable_sweep(spec)
            if match is not None:
                reusable_pending += 1
                print(f"REUSABLE {spec['id']:26s} matches {os.path.relpath(match[0], ROOT)}")
            else:
                todo += 1
                print(f"TODO     {spec['id']:26s}")
    total_done = done_reused + done_exec
    print(
        f"\n{total_done}/{len(specs)} completed "
        f"(reused={done_reused}, executed={done_exec}, reusable_pending={reusable_pending}, todo={todo})"
    )


def main():
    parser = argparse.ArgumentParser(description="Run or inspect the 27-configuration DQN hyperparameter grid.")
    parser.add_argument("--status", action="store_true", help="Print status of all 27 configurations and exit.")
    parser.add_argument("--force", action="store_true", help="Re-run all configurations even if already saved.")
    parser.add_argument("--plots-only", action="store_true", help="Regenerate summary files and heatmaps only.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (default: 1).")
    args = parser.parse_args()

    os.makedirs(GRID_JOBS_DIR, exist_ok=True)
    os.makedirs(GRID_PLOTS_DIR, exist_ok=True)
    specs = build_grid_specs()

    if args.status:
        print_status(specs)
        return

    if args.plots_only:
        summary = export_summary_and_plots(specs)
        logger.info("Exported grid27 summary (%d/%d complete).", summary["completed_configs"], summary["total_configs"])
        return

    pending = []
    for spec in specs:
        p = job_path(spec["id"])
        if not args.force and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                existing = json.load(f)
            if _config_matches_spec(existing.get("config"), spec):
                continue

        if not args.force:
            match = find_reusable_sweep(spec)
            if match is not None:
                src_path, src_data = match
                rel_src = os.path.relpath(src_path, ROOT).replace("\\", "/")
                rec = _normalize_record(spec, src_data, source="reused", reused_from=rel_src)
                _save_json_atomic(rec, p)
                logger.info(
                    "[%s] reused verified result from %s (best_val=%.1f)",
                    spec["id"], rel_src, rec["best_val"],
                )
                continue

        pending.append(spec)

    if pending:
        workers = max(1, int(args.workers))
        logger.info("Running %d missing grid27 configurations (workers=%d)...", len(pending), workers)
        if workers == 1:
            for spec in pending:
                rec = run_single_spec(spec)
                logger.info(
                    "[%s] DONE | best_val=%.1f | train20=%.1f | conv=%s | wall=%.1fs",
                    rec["id"], rec["best_val"], rec["final_train_mean20"],
                    rec["convergence_episode"], rec["wall_time_s"],
                )
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_single_spec, spec): spec for spec in pending}
                for fut in as_completed(futures):
                    rec = fut.result()
                    logger.info(
                        "[%s] DONE | best_val=%.1f | train20=%.1f | conv=%s | wall=%.1fs",
                        rec["id"], rec["best_val"], rec["final_train_mean20"],
                        rec["convergence_episode"], rec["wall_time_s"],
                    )

    summary = export_summary_and_plots(specs)
    best = summary.get("best_by_validation")
    if best:
        logger.info(
            "Grid27 complete: %d/%d configs (reused=%d, executed=%d) | best by validation: %s (best_val=%.1f)",
            summary["completed_configs"],
            summary["total_configs"],
            summary["reused_configs"],
            summary["newly_executed_configs"],
            best["id"],
            best["best_val"],
        )


if __name__ == "__main__":
    main()
