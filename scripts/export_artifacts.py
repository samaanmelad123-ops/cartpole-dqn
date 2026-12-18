"""Turn the finished main run into deliverables: weights, log, plots, and GIF.

Works in two modes automatically:
  1. Full trainer checkpoint mode: if `results/ckpts/main.pth` exists (created by
     `scripts/run_experiments.py`), loads the trainer, selects the best-validation
     network, exports `results/cartpole_dqn.pth`, and rebuilds all artifacts.
  2. Standalone model fallback mode: if `results/ckpts/main.pth` is not present
     (for example in the cleaned submission package), loads `results/cartpole_dqn.pth`
     together with `results/training_log.json` (or `results/jobs/main.json`) and
     regenerates all plots, GIF, and live 100-episode evaluation.
"""

import glob
import json
import os
import sys

import gymnasium as gym
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from cartpole_dqn import (  # noqa: E402
    DQNTrainer,
    DEFAULT_EVAL_SEED,
    evaluate_agent,
    evaluate_random_baseline,
    get_logger,
    load_model,
    save_model,
    plot_random_rewards_histogram,
    plot_environment_dynamics,
    plot_training_progress,
    plot_epsilon_decay,
    plot_policy,
    plot_q_values,
    plot_buffer_comparison,
    plot_architecture_comparison,
    plot_target_update_comparison,
    plot_sweep_heatmap,
    plot_exploration_comparison,
    record_episode_gif,
)
from cartpole_dqn.utils import save_json  # noqa: E402

logger = get_logger("export_artifacts")

RES = os.path.join(ROOT, "results")
CKPT = os.path.join(RES, "ckpts", "main.pth")
MODEL_PATH = os.path.join(RES, "cartpole_dqn.pth")
LOG_PATH = os.path.join(RES, "training_log.json")
MAIN_JOB_PATH = os.path.join(RES, "jobs", "main.json")
JOBS_DIR = os.path.join(RES, "jobs")


def _load_main_artifacts():
    """Load (q_network, history, meta) from trainer checkpoint or saved model."""
    if os.path.exists(CKPT):
        env = gym.make("CartPole-v1")
        trainer = DQNTrainer.load_checkpoint(CKPT, env=env, verbose=False)
        try:
            q_network = trainer.use_best_network()
            history = dict(trainer.history)
            meta = {
                "source": CKPT,
                "episodes": len(history.get("training_rewards", [])),
                "total_steps": trainer.global_step,
                "wall_time_s": history.get("wall_time_s", trainer.wall_time_s),
                "best_val": trainer.best_val if trainer.best_val > float("-inf") else None,
                "best_episode": trainer.best_episode,
                "selected_checkpoint": history.get("selected_checkpoint", "best_val"),
                "final_state_dict": trainer.final_state_dict,
                "resave_model": True,
            }
            return q_network, history, meta
        finally:
            trainer.close()
            env.close()

    if os.path.exists(MODEL_PATH):
        q_network, ckpt = load_model(MODEL_PATH)
        log_source = None
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, encoding="utf-8") as f:
                log_source = json.load(f)
        elif os.path.exists(MAIN_JOB_PATH):
            with open(MAIN_JOB_PATH, encoding="utf-8") as f:
                log_source = json.load(f)

        if log_source is not None:
            rewards = log_source.get("training_rewards", ckpt.get("training_rewards", []))
            history = {
                "config": log_source.get("config", ckpt.get("config", {})),
                "training_rewards": rewards,
                "episode_steps": log_source.get("episode_steps", [int(r) for r in rewards]),
                "episode_losses": log_source.get("episode_losses", ckpt.get("episode_losses", [])),
                "episode_td_error": log_source.get("episode_td_error", []),
                "epsilons": log_source.get("epsilons", ckpt.get("epsilons", [])),
                "validation": log_source.get("validation", ckpt.get("validation_rewards", [])),
                "best_val": log_source.get("best_val", ckpt.get("best_val")),
                "best_episode": log_source.get("best_episode", ckpt.get("best_episode")),
                "selected_checkpoint": log_source.get(
                    "selected_checkpoint", ckpt.get("selected_checkpoint", "best_val")
                ),
            }
            total_steps = log_source.get("total_steps", int(sum(history["episode_steps"])))
            wall_time_s = log_source.get("wall_time_s", 0.0)
        else:
            rewards = ckpt.get("training_rewards", [])
            history = {
                "config": ckpt.get("config", {}),
                "training_rewards": rewards,
                "episode_steps": [int(r) for r in rewards],
                "episode_losses": ckpt.get("episode_losses", []),
                "episode_td_error": [],
                "epsilons": ckpt.get("epsilons", []),
                "validation": ckpt.get("validation_rewards", []),
                "best_val": ckpt.get("best_val"),
                "best_episode": ckpt.get("best_episode"),
                "selected_checkpoint": ckpt.get("selected_checkpoint", "best_val"),
            }
            total_steps = int(sum(history["episode_steps"]))
            wall_time_s = 0.0

        meta = {
            "source": MODEL_PATH,
            "episodes": len(history["training_rewards"]),
            "total_steps": total_steps,
            "wall_time_s": wall_time_s,
            "best_val": history.get("best_val"),
            "best_episode": history.get("best_episode"),
            "selected_checkpoint": history.get("selected_checkpoint", "best_val"),
            "final_state_dict": ckpt.get("final_model_state_dict"),
            "resave_model": False,
        }
        return q_network, history, meta

    raise FileNotFoundError(
        "No trained model found to export artifacts from.\n"
        f"  Checked trainer checkpoint: {CKPT}\n"
        f"  Checked standalone model:   {MODEL_PATH}\n"
        "Run `python train.py` or `python scripts/run_experiments.py --only main` first."
    )


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _export_stage5_plots(plots_dir):
    """Regenerate Stage 5 comparison figures whenever their raw JSON logs exist."""
    sweep_files = sorted(glob.glob(os.path.join(JOBS_DIR, "sweep_*.json")))
    if sweep_files:
        sweep_res = [_read_json(p) for p in sweep_files]
        plot_sweep_heatmap(sweep_res, os.path.join(plots_dir, "sweep_heatmap.png"))

    buf_files = sorted(glob.glob(os.path.join(JOBS_DIR, "buffer_*.json")))
    if buf_files:
        buf_res = [_read_json(p) for p in buf_files]
        plot_buffer_comparison(buf_res, os.path.join(plots_dir, "buffer_comparison.png"))

    arch_files = [
        os.path.join(JOBS_DIR, f"arch_{name}.json")
        for name in ("Shallow", "Deep", "Wide")
        if os.path.exists(os.path.join(JOBS_DIR, f"arch_{name}.json"))
    ]
    if len(arch_files) >= 2:
        arch_res = [_read_json(p) for p in arch_files]
        plot_architecture_comparison(arch_res, os.path.join(plots_dir, "arch_comparison.png"))

    tuf10_path = os.path.join(JOBS_DIR, "tuf_10.json")
    if os.path.exists(MAIN_JOB_PATH) and os.path.exists(tuf10_path):
        main_res = _read_json(MAIN_JOB_PATH)
        tuf10_res = _read_json(tuf10_path)
        plot_target_update_comparison(
            main_res, tuf10_res, os.path.join(plots_dir, "target_update_comparison.png")
        )

    eps_files = sorted(glob.glob(os.path.join(JOBS_DIR, "eps_decay_*.json")))
    if len(eps_files) >= 2:
        eps_res = [_read_json(p) for p in eps_files]
        plot_exploration_comparison(eps_res, os.path.join(plots_dir, "exploration_comparison.png"))


def main():
    torch.set_num_threads(1)
    q_network, history, meta = _load_main_artifacts()
    logger.info(
        "Loaded main run from %s: %d episodes, best validation %s at episode %s (checkpoint: %s)",
        meta["source"], meta["episodes"], meta["best_val"], meta["best_episode"], meta["selected_checkpoint"],
    )

    if meta["resave_model"]:
        save_model(
            q_network,
            history,
            MODEL_PATH,
            extra={
                "best_val": meta["best_val"],
                "best_episode": meta["best_episode"],
                "selected_checkpoint": meta["selected_checkpoint"],
                "final_model_state_dict": meta["final_state_dict"],
                "target_update_freq": history.get("config", {}).get("target_update_freq"),
            },
        )

    evaluation = evaluate_agent(q_network, episodes=100, seed=DEFAULT_EVAL_SEED, log_results=True)

    plots_dir = os.path.join(RES, "plots")
    videos_dir = os.path.join(RES, "videos")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(videos_dir, exist_ok=True)

    baseline = evaluate_random_baseline(episodes=100, seed=1000, log_summary=True)
    plot_random_rewards_histogram(baseline["rewards"], os.path.join(plots_dir, "random_baseline_hist.png"))
    plot_environment_dynamics(seed=1000, path=os.path.join(plots_dir, "environment_dynamics.png"))
    plot_training_progress(history, os.path.join(plots_dir, "training_curves.png"))
    plot_epsilon_decay(history, os.path.join(plots_dir, "epsilon_decay.png"))
    plot_policy(q_network, os.path.join(plots_dir, "policy.png"))
    plot_policy(
        q_network,
        os.path.join(plots_dir, "policy_20x20.png"),
        n=20,
        angle_limit=0.2,
        title="Greedy policy in state space (20x20 grid, velocities = 0)",
    )
    plot_q_values(q_network, os.path.join(plots_dir, "q_values.png"))
    _export_stage5_plots(plots_dir)
    gif_info = record_episode_gif(
        q_network, os.path.join(videos_dir, "cartpole_agent.gif"), return_info=True
    )

    log = {
        "config": history.get("config", {}),
        "episodes": meta["episodes"],
        "total_steps": meta["total_steps"],
        "wall_time_s": meta["wall_time_s"],
        "ms_per_step": 1000.0 * meta["wall_time_s"] / max(meta["total_steps"], 1),
        "best_val": meta["best_val"],
        "best_episode": meta["best_episode"],
        "selected_checkpoint": meta["selected_checkpoint"],
        "training_rewards": history.get("training_rewards", []),
        "episode_steps": history.get("episode_steps", []),
        "episode_losses": history.get("episode_losses", []),
        "episode_td_error": history.get("episode_td_error", []),
        "epsilons": history.get("epsilons", []),
        "validation": history.get("validation", []),
        "evaluation": evaluation,
        "gif_frames": gif_info["gif_frames"],
        "gif_episode_steps": gif_info["episode_steps"],
        "gif_seed": gif_info["seed"],
        "gif_duration_ms": gif_info["total_duration_ms"],
    }
    save_json(log, LOG_PATH)
    logger.info("Wrote %s", LOG_PATH)


if __name__ == "__main__":
    main()
