"""Command-line training script.

    python train.py                       # reported run: 600 episodes, target network refreshed every episode
    python train.py --episodes 300 --lr 5e-4 --hidden-dim 256
    python train.py --eval-episodes 100   # train, then evaluate on 100 episodes
    python train.py --no-use-best         # keep final-episode weights instead of best-validation weights
    python train.py --force-overwrite     # allow overwriting a superior existing checkpoint

Safety guard:
    When invoked without `--tag` and without `--force-overwrite`, if an existing
    `results/cartpole_dqn.pth` has a strictly better evaluation or validation
    score than the newly trained model (for example during a short 20-episode
    smoke test), the existing superior artifacts are preserved and the new run
    is written with a safe `_ep{episodes}` suffix instead.
"""

import argparse
import json
import os

import gymnasium as gym
import torch

from cartpole_dqn import (
    DQNTrainer, evaluate_agent, set_seed, save_model, get_logger,
    plot_training_progress, plot_epsilon_decay, plot_policy, plot_q_values,
    record_episode_gif, DEFAULT_EVAL_SEED,
)
from cartpole_dqn.utils import save_json

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
logger = get_logger("train")


def _existing_primary_score():
    """Return (eval_mean, best_val) of the existing primary checkpoint, or None."""
    model_path = os.path.join(RESULTS, "cartpole_dqn.pth")
    if not os.path.exists(model_path):
        return None
    best_val = None
    eval_mean = None
    try:
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        best_val = ck.get("best_val")
    except Exception:
        return None
    log_path = os.path.join(RESULTS, "training_log.json")
    if os.path.exists(log_path):
        try:
            with open(log_path, encoding="utf-8") as f:
                lg = json.load(f)
            if lg.get("episodes") == len(ck.get("training_rewards", [])):
                eval_mean = lg.get("evaluation", {}).get("mean")
        except Exception:
            pass
    return (eval_mean, best_val)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--buffer-capacity", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--target-update-freq", type=int, default=1)
    p.add_argument("--arch", default="Shallow", choices=["Shallow", "Deep", "Wide"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--bootstrap-on-truncation", action="store_true",
                   help="Bootstrap across 500-step time limits (default: treat truncation as done, per brief)")
    p.add_argument("--no-use-best", action="store_true",
                   help="Evaluate and save the final-episode weights instead of best-validation weights")
    p.add_argument("--force-overwrite", action="store_true",
                   help="Overwrite results/cartpole_dqn.pth even if an existing checkpoint scores higher")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    torch.set_num_threads(1)
    set_seed(args.seed)

    env = gym.make("CartPole-v1")
    trainer = DQNTrainer(
        env,
        episodes=args.episodes,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        buffer_capacity=args.buffer_capacity,
        batch_size=args.batch_size,
        gamma=args.gamma,
        target_update_freq=args.target_update_freq,
        arch=args.arch,
        seed=args.seed,
        val_every=args.val_every,
        bootstrap_on_truncation=args.bootstrap_on_truncation,
        eval_seed=DEFAULT_EVAL_SEED,
        eval_episodes=args.eval_episodes,
    )
    try:
        history = trainer.train(show_progress=True)
        if not args.no_use_best and trainer.best_state_dict is not None:
            net = trainer.use_best_network()
        else:
            net = trainer.use_final_network()

        evaluation = evaluate_agent(
            net, episodes=args.eval_episodes, seed=DEFAULT_EVAL_SEED, log_results=True
        )
        logger.info(
            "Selected checkpoint: %s (best_val=%s at ep %s)",
            history.get("selected_checkpoint"),
            history.get("best_val"),
            history.get("best_episode"),
        )

        suffix = f"_{args.tag}" if args.tag else ""
        if not suffix and not args.force_overwrite:
            existing = _existing_primary_score()
            if existing is not None:
                ex_eval, ex_val = existing
                new_eval = evaluation["mean"]
                new_val = history.get("best_val")
                existing_better = (
                    (ex_eval is not None and ex_eval > new_eval)
                    or (ex_eval is None and ex_val is not None and new_val is not None and ex_val > new_val)
                )
                if existing_better:
                    suffix = f"_ep{args.episodes}"
                    logger.warning(
                        "[Safety Guard] Existing results/cartpole_dqn.pth scores higher "
                        "(existing eval=%s, best_val=%s vs new eval=%.1f, best_val=%s). "
                        "Preserving primary artifacts and saving this run with suffix '%s'. "
                        "Pass --force-overwrite to replace it.",
                        ex_eval, ex_val, new_eval, new_val, suffix,
                    )

        os.makedirs(os.path.join(RESULTS, "plots"), exist_ok=True)
        os.makedirs(os.path.join(RESULTS, "videos"), exist_ok=True)

        save_model(
            net,
            history,
            os.path.join(RESULTS, f"cartpole_dqn{suffix}.pth"),
            extra={
                "best_val": trainer.best_val if trainer.best_val > float("-inf") else None,
                "best_episode": trainer.best_episode,
                "selected_checkpoint": history.get("selected_checkpoint", "final"),
                "final_model_state_dict": trainer.final_state_dict,
                "target_update_freq": args.target_update_freq,
            },
        )

        plot_training_progress(history, os.path.join(RESULTS, "plots", f"training_curves{suffix}.png"))
        plot_epsilon_decay(history, os.path.join(RESULTS, "plots", f"epsilon_decay{suffix}.png"))
        plot_policy(net, os.path.join(RESULTS, "plots", f"policy{suffix}.png"))
        plot_q_values(net, os.path.join(RESULTS, "plots", f"q_values{suffix}.png"))
        gif_info = record_episode_gif(
            net, os.path.join(RESULTS, "videos", f"cartpole_agent{suffix}.gif"), return_info=True
        )

        log = {
            "config": history["config"],
            "episodes": len(history["training_rewards"]),
            "total_steps": history["total_steps"],
            "wall_time_s": history["wall_time_s"],
            "ms_per_step": 1000.0 * history["wall_time_s"] / max(history["total_steps"], 1),
            "best_val": history.get("best_val"),
            "best_episode": history.get("best_episode"),
            "selected_checkpoint": history.get("selected_checkpoint"),
            "training_rewards": history["training_rewards"],
            "episode_steps": history["episode_steps"],
            "episode_losses": history["episode_losses"],
            "episode_td_error": history["episode_td_error"],
            "epsilons": history["epsilons"],
            "validation": history["validation"],
            "evaluation": evaluation,
            "gif_frames": gif_info["gif_frames"],
            "gif_episode_steps": gif_info["episode_steps"],
            "gif_seed": gif_info["seed"],
            "gif_duration_ms": gif_info["total_duration_ms"],
        }
        save_json(log, os.path.join(RESULTS, f"training_log{suffix}.json"))
        logger.info(
            "Total training time: %.1f s for %d steps (log saved to results/training_log%s.json)",
            history["wall_time_s"], history["total_steps"], suffix,
        )
    finally:
        trainer.close()
        env.close()


if __name__ == "__main__":
    main()
