"""CartPole-v1 Deep Q-Network package.

Computational Cognitive Science - Fall 2026
Project: The Curious CartPole - Mastering Balance with Q-Learning

Modules:
    logging_utils.py : structured logging and progress bars
    environment.py   : environment inspection, random baseline, and dynamics visuals
    replay_buffer.py : fixed-capacity circular experience replay memory
    network.py       : DQN, DeepDQN, and WideDQN Q-network architectures
    training.py      : Bellman update, training loop, validation, and evaluation
    utils.py         : plotting, Q-value diagnostics, checkpoint I/O, seeding, and GIF recording
    simulation.py    : real-time Gymnasium + trained DQN simulation controller
"""

from .logging_utils import configure_logging, get_logger, progress_bar
from .environment import (
    STATE_VARIABLE_DESCRIPTIONS,
    inspect_environment,
    run_random_agent,
    evaluate_random_baseline,
    collect_state_statistics,
    plot_random_rewards_histogram,
    capture_environment_dynamics,
    plot_environment_dynamics,
)
from .replay_buffer import ReplayBuffer
from .network import DQN, DeepDQN, WideDQN, build_network, infer_network_metadata, ARCHITECTURES
from .training import (
    DEFAULT_VAL_SEEDS,
    DEFAULT_EVAL_SEED,
    DEFAULT_EVAL_EPISODES,
    assert_disjoint_seeds,
    DQNTrainer,
    train_batch,
    train_episode,
    train_dqn,
    validate_agent,
    evaluate_agent,
)
from .utils import (
    set_seed,
    save_model,
    load_model,
    compute_q_value_diagnostics,
    plot_training_progress,
    plot_epsilon_decay,
    plot_policy,
    plot_q_values,
    plot_buffer_comparison,
    plot_architecture_comparison,
    plot_target_update_comparison,
    plot_sweep_heatmap,
    plot_grid27_heatmap,
    plot_grid27_overview,
    plot_exploration_comparison,
    inspect_gif,
    record_episode_gif,
)
from .simulation import LiveCartPoleSimulation

__all__ = [
    "configure_logging",
    "get_logger",
    "progress_bar",
    "STATE_VARIABLE_DESCRIPTIONS",
    "inspect_environment",
    "run_random_agent",
    "evaluate_random_baseline",
    "collect_state_statistics",
    "plot_random_rewards_histogram",
    "capture_environment_dynamics",
    "plot_environment_dynamics",
    "ReplayBuffer",
    "DQN",
    "DeepDQN",
    "WideDQN",
    "build_network",
    "infer_network_metadata",
    "ARCHITECTURES",
    "DEFAULT_VAL_SEEDS",
    "DEFAULT_EVAL_SEED",
    "DEFAULT_EVAL_EPISODES",
    "assert_disjoint_seeds",
    "DQNTrainer",
    "train_batch",
    "train_episode",
    "train_dqn",
    "validate_agent",
    "evaluate_agent",
    "set_seed",
    "save_model",
    "load_model",
    "compute_q_value_diagnostics",
    "plot_training_progress",
    "plot_epsilon_decay",
    "plot_policy",
    "plot_q_values",
    "plot_buffer_comparison",
    "plot_architecture_comparison",
    "plot_target_update_comparison",
    "plot_sweep_heatmap",
    "plot_grid27_heatmap",
    "plot_grid27_overview",
    "plot_exploration_comparison",
    "inspect_gif",
    "record_episode_gif",
    "LiveCartPoleSimulation",
]
