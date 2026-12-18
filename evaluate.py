"""Command-line evaluation script for a saved CartPole-v1 DQN checkpoint.

Usage:
    python evaluate.py
    python evaluate.py --model results/cartpole_dqn.pth --episodes 100 --seed 12345
"""

import argparse
import os

import torch

from cartpole_dqn import (
    DEFAULT_EVAL_EPISODES,
    DEFAULT_EVAL_SEED,
    compute_q_value_diagnostics,
    evaluate_agent,
    get_logger,
    load_model,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "results", "cartpole_dqn.pth")
logger = get_logger("evaluate")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained CartPole-v1 DQN model.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to saved .pth checkpoint")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EVAL_EPISODES, help="Number of greedy episodes")
    parser.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED, help="Starting evaluation seed")
    parser.add_argument("--no-diagnostics", action="store_true", help="Skip Q-value overestimation diagnostic")
    args = parser.parse_args()

    torch.set_num_threads(1)
    q_network, ckpt = load_model(args.model)
    n_params = sum(p.numel() for p in q_network.parameters())
    logger.info(
        "Checkpoint summary | arch=%s | hidden_dims=%s | params=%d | best_val=%s (ep %s) | selected=%s",
        ckpt.get("arch"),
        ckpt.get("hidden_dims"),
        n_params,
        ckpt.get("best_val"),
        ckpt.get("best_episode"),
        ckpt.get("selected_checkpoint"),
    )

    result = evaluate_agent(
        q_network,
        episodes=args.episodes,
        seed=args.seed,
        log_results=True,
    )

    if not args.no_diagnostics:
        gamma = float(ckpt.get("config", {}).get("gamma", 0.99))
        diag = compute_q_value_diagnostics(q_network, gamma=gamma)
        logger.info(
            "Q-value diagnostic | upright Q=[%.2f, %.2f] vs theoretical bound %.1f (ratio %.2fx, %.1f%% grid over bound)",
            diag["q0_left"],
            diag["q0_right"],
            diag["theoretical_inf_bound"],
            diag["overestimation_ratio_center"],
            diag["pct_grid_over_theoretical_bound"],
        )

    return result


if __name__ == "__main__":
    main()
