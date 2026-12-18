"""Record and verify an animated GIF demonstration from the trained DQN checkpoint.

Usage:
    python scripts/generate_gif.py
    python scripts/generate_gif.py --seed 7 --fps 30
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from cartpole_dqn import get_logger, inspect_gif, load_model, record_episode_gif  # noqa: E402

logger = get_logger("generate_gif")


def main():
    parser = argparse.ArgumentParser(description="Record a greedy CartPole-v1 episode GIF from trained DQN.")
    parser.add_argument(
        "--model",
        default=os.path.join(ROOT, "results", "cartpole_dqn.pth"),
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(ROOT, "results", "videos", "cartpole_agent.gif"),
        help="Output GIF path",
    )
    parser.add_argument("--seed", type=int, default=7, help="Environment seed for recorded episode")
    parser.add_argument("--fps", type=int, default=30, help="Target GIF frames per second")
    args = parser.parse_args()

    torch.set_num_threads(1)
    q_network, _ = load_model(args.model)
    info = record_episode_gif(q_network, path=args.output, seed=args.seed, fps=args.fps, return_info=True)
    verified = inspect_gif(args.output)
    assert verified["gif_frames"] == info["gif_frames"]
    logger.info(
        "GIF verified | path=%s | episode_steps=%d | reward=%.1f | stored_frames=%d | duration=%.2fs | size=%s",
        info["path"],
        info["episode_steps"],
        info["episode_reward"],
        verified["gif_frames"],
        verified["total_duration_ms"] / 1000.0,
        verified["size"],
    )


if __name__ == "__main__":
    main()
