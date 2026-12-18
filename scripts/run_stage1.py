"""Stage 1 CLI: Environment Setup, Random Baseline, State Analysis & Dynamics Visuals.

Usage:
    python scripts/run_stage1.py
    python scripts/run_stage1.py --episodes 100 --seed 1000
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from cartpole_dqn import (  # noqa: E402
    collect_state_statistics,
    evaluate_random_baseline,
    get_logger,
    inspect_environment,
    plot_environment_dynamics,
    plot_random_rewards_histogram,
    run_random_agent,
)

logger = get_logger("stage1")


def main():
    parser = argparse.ArgumentParser(description="Run Stage 1 CartPole-v1 exploration and baseline.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of seeded random baseline episodes")
    parser.add_argument("--seed", type=int, default=1000, help="Random seed for reproducible baseline")
    parser.add_argument(
        "--plots-dir",
        default=os.path.join(ROOT, "results", "plots"),
        help="Directory to save Stage 1 plots",
    )
    args = parser.parse_args()

    logger.info("=== Stage 1: CartPole-v1 Environment Setup & Understanding ===")
    spec = inspect_environment(seed=0, log_output=True)

    logger.info("Running quick 5-episode random demo (seed=1)...")
    demo_rewards = run_random_agent(episodes=5, seed=1, log_episodes=True)
    logger.info("5-episode random mean reward: %.1f", sum(demo_rewards) / len(demo_rewards))

    baseline = evaluate_random_baseline(episodes=args.episodes, seed=args.seed, log_summary=True)
    stats = collect_state_statistics(episodes=args.episodes, seed=args.seed)

    logger.info("Collected %d transitions across %d random episodes:", stats["n_transitions"], args.episodes)
    for row in stats["rows"]:
        logger.info(
            "  %-32s | bounds=[%s, %s] | term=%-26s | emp=[%+.3f, %+.3f] (mean=%+.3f, std=%.3f)",
            row["variable"],
            f"{row['obs_low']:.4g}",
            f"{row['obs_high']:.4g}",
            row["termination"],
            row["emp_min"],
            row["emp_max"],
            row["emp_mean"],
            row["emp_std"],
        )

    os.makedirs(args.plots_dir, exist_ok=True)
    hist_path = os.path.join(args.plots_dir, "random_baseline_hist.png")
    dyn_path = os.path.join(args.plots_dir, "environment_dynamics.png")
    plot_random_rewards_histogram(baseline["rewards"], path=hist_path, show=False)
    plot_environment_dynamics(seed=args.seed, path=dyn_path, show=False)

    logger.info(
        "Stage 1 completed cleanly | state_shape=%s | actions=%d | max_steps=%d | random_mean=%.1f +- %.1f",
        spec["observation_space_shape"],
        spec["action_space_size"],
        spec["max_episode_steps"],
        baseline["mean"],
        baseline["std"],
    )


if __name__ == "__main__":
    main()
