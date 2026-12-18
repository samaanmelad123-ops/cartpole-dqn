"""Resumable experiment driver for controlled DQN studies.

Runs the main 600-episode training, target-update ablation, 3x3 learning-rate
and hidden-dimension sweep, replay-buffer sweep, 500-episode architecture
comparison, and epsilon-decay study as checkpointed jobs with full RNG state
persistence so interrupted runs resume deterministically.

    python scripts/run_experiments.py               # work for ~90 s, then stop
    python scripts/run_experiments.py --budget 600  # larger time slice
    python scripts/run_experiments.py --status      # show all job progress
    python scripts/run_experiments.py --status all  # filter: main, tuf, sweep, buffer, arch, exploration
"""

import argparse
import inspect
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from cartpole_dqn import (  # noqa: E402
    DQNTrainer,
    DEFAULT_VAL_SEEDS,
    DEFAULT_EVAL_SEED,
    evaluate_agent,
    get_logger,
    set_seed,
)

logger = get_logger("experiments")

RESULTS = os.path.join(ROOT, "results")
CKPTS = os.path.join(RESULTS, "ckpts")
JOBOUT = os.path.join(RESULTS, "jobs")
JOBS_FILE = os.path.join(RESULTS, "jobs.json")

# All jobs share strictly disjoint validation seeds (50000..50004) and final
# evaluation seeds (12345..12444) vs training episode seeds [42..42+episodes-1].
MAIN = dict(
    episodes=600,
    hidden_dim=128,
    lr=1e-3,
    buffer_capacity=10000,
    batch_size=64,
    gamma=0.99,
    seed=42,
    target_update_freq=1,
    val_every=50,
    val_episodes=5,
    val_seeds=list(DEFAULT_VAL_SEEDS),
)
SWEEP_EPISODES = 200
BUFFER_EPISODES = 400       # Exceeds 10,000 steps so 1k, 10k, and 50k buffers diverge in eviction behavior
ARCH_EPISODES = 500         # Sufficient horizon to observe convergence across architectures
EXPLORATION_EPISODES = 400


def build_jobs():
    jobs = [
        dict(id="main", kind="main", arch="Shallow", **MAIN),
        # Controlled target-update ablation: identical to `main` except target_update_freq=10.
        dict(
            id="tuf_10",
            kind="tuf",
            arch="Shallow",
            **{**MAIN, "target_update_freq": 10},
        ),
    ]
    for lr in [1e-2, 1e-3, 1e-4]:
        for hd in [64, 128, 256]:
            jobs.append(dict(
                id=f"sweep_lr{lr:g}_h{hd}",
                kind="sweep",
                episodes=SWEEP_EPISODES,
                hidden_dim=hd,
                lr=lr,
                buffer_capacity=10000,
                batch_size=64,
                gamma=0.99,
                seed=42,
                target_update_freq=1,
                arch="Shallow",
                val_every=50,
                val_episodes=5,
                val_seeds=list(DEFAULT_VAL_SEEDS),
                lr_label=f"{lr:g}",
                hidden_label=str(hd),
            ))
    for cap in [1000, 10000, 50000]:
        jobs.append(dict(
            id=f"buffer_{cap}",
            kind="buffer",
            episodes=BUFFER_EPISODES,
            hidden_dim=128,
            lr=1e-3,
            buffer_capacity=cap,
            batch_size=64,
            gamma=0.99,
            seed=42,
            target_update_freq=1,
            arch="Shallow",
            val_every=50,
            val_episodes=5,
            val_seeds=list(DEFAULT_VAL_SEEDS),
            buffer_label=str(cap),
        ))
    for arch in ["Shallow", "Deep", "Wide"]:
        jobs.append(dict(
            id=f"arch_{arch}",
            kind="arch",
            episodes=ARCH_EPISODES,
            hidden_dim=128,
            lr=1e-3,
            buffer_capacity=10000,
            batch_size=64,
            gamma=0.99,
            seed=42,
            target_update_freq=1,
            arch=arch,
            val_every=50,
            val_episodes=5,
            val_seeds=list(DEFAULT_VAL_SEEDS),
        ))
    for eps_decay in [30, 200, 800]:
        jobs.append(dict(
            id=f"eps_decay_{eps_decay}",
            kind="exploration",
            episodes=EXPLORATION_EPISODES,
            hidden_dim=128,
            lr=1e-3,
            buffer_capacity=10000,
            batch_size=64,
            gamma=0.99,
            seed=42,
            target_update_freq=1,
            epsilon_decay=eps_decay,
            arch="Shallow",
            val_every=50,
            val_episodes=5,
            val_seeds=list(DEFAULT_VAL_SEEDS),
            decay_label=str(eps_decay),
        ))
    return jobs


def load_jobs(rebuild=False):
    if rebuild or not os.path.exists(JOBS_FILE):
        jobs = build_jobs()
        os.makedirs(RESULTS, exist_ok=True)
        with open(JOBS_FILE, "w", encoding="utf-8") as f:
            json.dump(jobs, f, indent=2)
        return jobs
    with open(JOBS_FILE, encoding="utf-8") as f:
        return json.load(f)


def result_path(job_id):
    return os.path.join(JOBOUT, f"{job_id}.json")


def summarize(trainer, evaluation=None):
    """Extract summary metrics and learning curves from a completed trainer."""
    h = trainer.history
    rewards = np.array(h["training_rewards"])
    val = h["validation"]
    steps = np.array(h["episode_steps"])
    over = np.where(rewards > 195)[0]
    tail = min(20, len(rewards))
    out = {
        "id": None,
        "episodes": len(rewards),
        "total_steps": trainer.global_step,
        "wall_time_s": round(trainer.wall_time_s, 2),
        "ms_per_step": round(1000 * trainer.wall_time_s / max(trainer.global_step, 1), 3),
        "best_val": trainer.best_val if trainer.best_val > float("-inf") else None,
        "best_episode": trainer.best_episode,
        "selected_checkpoint": h.get("selected_checkpoint", "best_val"),
        "final_val": val[-1]["mean"] if val else None,
        "final_train_mean20": float(rewards[-tail:].mean()),
        "mean_steps_last20": float(steps[-tail:].mean()),
        "convergence_episode": int(over[0]) if len(over) else None,
        "episodes_over_195": int(len(over)),
        "final_epsilon": float(h["epsilons"][-1]),
        "final_loss": float(np.mean(h["episode_losses"][-tail:])),
        "final_td_error": float(np.mean(h["episode_td_error"][-tail:])),
        "config": h["config"],
        "training_rewards": [float(x) for x in rewards],
        "episode_steps": [int(x) for x in steps],
        "validation": val,
        "epsilons": [float(x) for x in h["epsilons"]],
        "episode_losses": [float(x) for x in h["episode_losses"]],
        "episode_td_error": [float(x) for x in h["episode_td_error"]],
    }
    if evaluation:
        out["evaluation"] = {k: v for k, v in evaluation.items() if k != "returns"}
        out["evaluation"]["returns"] = evaluation["returns"]
    return out


def run_job(job, budget_s):
    os.makedirs(CKPTS, exist_ok=True)
    os.makedirs(JOBOUT, exist_ok=True)
    job_id = job["id"]
    ckpt = os.path.join(CKPTS, f"{job_id}.pth")
    start = time.time()

    env = gym.make("CartPole-v1")
    trainer = None
    try:
        if os.path.exists(ckpt):
            trainer = DQNTrainer.load_checkpoint(ckpt, env=env, verbose=True)
            trainer.episodes = job["episodes"]
            logger.info(
                "[%s] resumed at episode %d/%d (%.0f s so far)",
                job_id, trainer.episode, trainer.episodes, trainer.wall_time_s,
            )
        else:
            set_seed(job.get("seed", 42))
            allowed = set(inspect.signature(DQNTrainer.__init__).parameters.keys())
            cfg = {
                k: v for k, v in job.items()
                if k in allowed and k not in ("self", "env", "episodes")
            }
            trainer = DQNTrainer(env, episodes=job["episodes"], verbose=True, **cfg)
            logger.info("[%s] starting fresh: %s", job_id, cfg)

        # Train in small blocks so checkpoints stay current without losing RNG determinism.
        while trainer.episode < trainer.episodes and (time.time() - start) < budget_s:
            trainer.train(n_episodes=10)
            trainer.save_checkpoint(ckpt)
            logger.info(
                "[%s] progress %d/%d episodes | %d steps | %.0fs elapsed this call",
                job_id, trainer.episode, trainer.episodes, trainer.global_step, time.time() - start,
            )

        finished = trainer.episode >= trainer.episodes
        if finished:
            trainer.use_best_network()
            evaluation = evaluate_agent(trainer.q_network, episodes=100, seed=DEFAULT_EVAL_SEED, log_results=True)
            summary = summarize(trainer, evaluation)
            summary["id"] = job_id
            summary["job"] = job
            with open(result_path(job_id), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            trainer.save_checkpoint(ckpt)
            logger.info(
                "[%s] DONE: eval %.1f +- %.1f | %d/100 at 500 | best_val %.1f (ep %s) | wall %.0fs",
                job_id, evaluation["mean"], evaluation["std"], evaluation["solved_500"],
                trainer.best_val, trainer.best_episode, trainer.wall_time_s,
            )
            return True
        logger.info("[%s] paused at episode %d/%d", job_id, trainer.episode, trainer.episodes)
        return False
    finally:
        if trainer is not None:
            trainer.close()
        env.close()


def status(jobs, filter_kind="all"):
    if filter_kind and filter_kind != "all":
        shown = [j for j in jobs if j.get("kind") == filter_kind or j.get("id") == filter_kind]
    else:
        shown = jobs
    done = 0
    for job in shown:
        p = result_path(job["id"])
        ck = os.path.join(CKPTS, f"{job['id']}.pth")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                s = json.load(f)
            done += 1
            ev = s.get("evaluation", {}).get("mean", float("nan"))
            print(f"DONE  {job['id']:22s} eval {ev:6.1f} best_val {s.get('best_val'):6.1f} "
                  f"final_train {s.get('final_train_mean20', float('nan')):6.1f} "
                  f"conv {str(s.get('convergence_episode')):>4s} wall {s.get('wall_time_s')} s")
        elif os.path.exists(ck):
            print(f"PAUSE {job['id']:22s} checkpoint present")
        else:
            print(f"TODO  {job['id']:22s}")
    print(f"{done}/{len(shown)} jobs finished")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=90.0, help="seconds of work per call")
    ap.add_argument(
        "--status",
        nargs="?",
        const="all",
        default=None,
        help="show job progress (optional filter: all, main, tuf, sweep, buffer, arch, exploration, or job id)",
    )
    ap.add_argument("--only", default=None, help="run only this job id or kind")
    ap.add_argument("--rebuild-jobs", action="store_true",
                    help="regenerate results/jobs.json from build_jobs()")
    args = ap.parse_args()

    torch.set_num_threads(1)
    jobs = load_jobs(rebuild=args.rebuild_jobs)
    if args.status is not None:
        status(jobs, filter_kind=args.status)
        return

    todo = [j for j in jobs if not os.path.exists(result_path(j["id"]))]
    if args.only:
        todo = [j for j in todo if j["id"] == args.only or j.get("kind") == args.only]
    if not todo:
        print("all requested jobs finished")
        status(jobs)
        return
    start = time.time()
    for job in todo:
        remaining = args.budget - (time.time() - start)
        if remaining < 15:
            break
        run_job(job, remaining)
    print()
    status(jobs)


if __name__ == "__main__":
    main()
