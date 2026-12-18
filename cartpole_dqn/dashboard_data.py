"""Artifact loading and inspection helpers for the Streamlit dashboard."""

import glob
import json
import os

import torch.nn as nn

from .network import build_network
from .utils import load_model

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
JOBS_DIR = os.path.join(RESULTS_DIR, "jobs")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
VIDEOS_DIR = os.path.join(RESULTS_DIR, "videos")
DEFAULT_MODEL_PATH = os.path.join(RESULTS_DIR, "cartpole_dqn.pth")
DEFAULT_LOG_PATH = os.path.join(RESULTS_DIR, "training_log.json")


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_training_log(path=DEFAULT_LOG_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Training log not found at {path}")
    return _read_json(path)


def load_experiment_groups(jobs_dir=JOBS_DIR):
    groups = {
        "main": None,
        "tuf_10": None,
        "sweep": [],
        "buffer": [],
        "arch": [],
        "exploration": [],
    }
    if not os.path.isdir(jobs_dir):
        return groups

    main_path = os.path.join(jobs_dir, "main.json")
    if os.path.exists(main_path):
        groups["main"] = _read_json(main_path)

    tuf_path = os.path.join(jobs_dir, "tuf_10.json")
    if os.path.exists(tuf_path):
        groups["tuf_10"] = _read_json(tuf_path)

    for p in sorted(glob.glob(os.path.join(jobs_dir, "sweep_*.json"))):
        groups["sweep"].append(_read_json(p))

    for p in sorted(glob.glob(os.path.join(jobs_dir, "buffer_*.json"))):
        groups["buffer"].append(_read_json(p))
    groups["buffer"].sort(key=lambda r: r["config"]["buffer_capacity"])

    for name in ("Shallow", "Deep", "Wide"):
        p = os.path.join(jobs_dir, f"arch_{name}.json")
        if os.path.exists(p):
            r = _read_json(p)
            r["n_params"] = int(sum(param.numel() for param in build_network(name, 4, 2, 128).parameters()))
            groups["arch"].append(r)

    for p in sorted(glob.glob(os.path.join(jobs_dir, "eps_decay_*.json"))):
        groups["exploration"].append(_read_json(p))
    groups["exploration"].sort(key=lambda r: r["config"]["epsilon_decay"])

    return groups


def inspect_model_checkpoint(path=DEFAULT_MODEL_PATH):
    q_network, ckpt = load_model(path)
    layers = []
    total_params = 0
    for idx, module in enumerate(q_network.network):
        n_params = int(sum(p.numel() for p in module.parameters()))
        total_params += n_params
        if isinstance(module, nn.Linear):
            layers.append({
                "index": idx,
                "layer": "Linear",
                "in_features": int(module.in_features),
                "out_features": int(module.out_features),
                "parameters": n_params,
            })
        else:
            layers.append({
                "index": idx,
                "layer": type(module).__name__,
                "in_features": "-",
                "out_features": "-",
                "parameters": n_params,
            })

    return {
        "path": path,
        "file_size_kb": round(os.path.getsize(path) / 1024.0, 1),
        "model_class": type(q_network).__name__,
        "arch": ckpt.get("arch", "Shallow"),
        "state_dim": int(ckpt.get("state_dim", 4)),
        "action_dim": int(ckpt.get("action_dim", 2)),
        "hidden_dim": int(ckpt.get("hidden_dim", 128)),
        "hidden_dims": list(ckpt.get("hidden_dims", [128, 128])),
        "total_parameters": total_params,
        "best_val": ckpt.get("best_val"),
        "best_episode": ckpt.get("best_episode"),
        "selected_checkpoint": ckpt.get("selected_checkpoint", "best_val"),
        "has_final_weights": ckpt.get("final_model_state_dict") is not None,
        "config": ckpt.get("config", {}),
        "layers": layers,
        "network": q_network,
        "checkpoint": ckpt,
    }


def load_markdown_doc(filename):
    path = os.path.join(ROOT_DIR, filename)
    if not os.path.exists(path):
        return f"*{filename} not found.*"
    with open(path, encoding="utf-8") as f:
        return f.read()


COGNITIVE_SCIENCE_CONNECTIONS = [
    {
        "title": "1. Dopamine = Temporal Difference (TD) Error",
        "explanation": (
            "Temporal-difference learning updates value predictions using the discrepancy between "
            "expected reward and actually experienced reward plus discounted future value: "
            "δ = r + γ max_a' Q_target(s', a') − Q_online(s, a)."
        ),
        "dqn_relation": (
            "In `cartpole_dqn/training.py` (`train_batch`), every mini-batch update computes the TD "
            "error tensor `td_error = target_q - current_q` and minimizes its squared magnitude via "
            "Adam with gradient clipping. Our logs track `episode_td_error` alongside MSE loss across "
            "all 600 training episodes."
        ),
        "biological_analogy": (
            "Classic electrophysiological recordings in primates (Schultz, Dayan, & Montague, 1997) "
            "show that phasic firing of midbrain dopamine neurons in the VTA and substantia nigra "
            "closely mirrors TD reward prediction errors: bursts when reward exceeds expectation "
            "(δ > 0), baseline firing when reward is fully predicted (δ ≈ 0), and suppression below "
            "baseline when an expected reward is omitted (δ < 0)."
        ),
        "limitations": (
            "Midbrain dopamine conveys a scalar broadcast signal modulating local three-factor "
            "synaptic plasticity, whereas DQN computes exact multi-layer vector gradients via "
            "backpropagation. Moreover, biological dopamine also responds to salience, novelty, "
            "movement kinematics, and distributional reward uncertainty rather than a single "
            "undistributed scalar TD error."
        ),
    },
    {
        "title": "2. Experience Replay = Memory Consolidation",
        "explanation": (
            "Learning directly from consecutive online steps causes strong temporal autocorrelation "
            "and catastrophic forgetting of earlier skills. Storing experiences in a memory buffer "
            "and revisiting random samples offline stabilizes representation learning."
        ),
        "dqn_relation": (
            "Our `ReplayBuffer` (`cartpole_dqn/replay_buffer.py`) stores `(s, a, r, s', done)` "
            "transitions in a fixed-capacity circular buffer (default 10,000) and draws uniform "
            "random mini-batches of 64 transitions at every step. Experiment 2 demonstrates that too "
            "small a buffer (1,000) induces mid-training forgetting while an intermediate capacity "
            "(10,000) balances retention and recency."
        ),
        "biological_analogy": (
            "In mammals, hippocampal place-cell ensembles rapidly encode waking episodes and later "
            "reactivate compressed sequences during slow-wave sleep and quiet rest (Wilson & "
            "McNaughton, 1994). Complementary Learning Systems theory proposes that this offline "
            "replay gradually transfers interleaved memories into neocortical networks without "
            "overwriting prior knowledge."
        ),
        "limitations": (
            "Biological replay is neither uniformly random nor stored as verbatim lossless tuples in "
            "a fixed ring buffer: hippocampal sharp-wave ripples exhibit structured forward and "
            "reverse temporal trajectories, prioritize high-salience or rewarding events, and operate "
            "over lossy, reconstructive neural engrams rather than exact floating-point arrays."
        ),
    },
    {
        "title": "3. Exploration vs. Exploitation (Curiosity vs. Habit / PFC)",
        "explanation": (
            "Any adaptive agent in an uncertain environment must balance trying unfamiliar actions "
            "to discover better long-term strategies (exploration) against repeating known high-value "
            "actions to maximize immediate return (exploitation)."
        ),
        "dqn_relation": (
            "Our DQN implements an exponential ε-greedy schedule `ε(e) = 0.01 + 0.99 * exp(-e / decay)` "
            "via `DQN.act()`. Experiment 5 directly contrasts fast (`decay=30`), balanced (`decay=200`), "
            "and slow (`decay=800`) schedules, empirically showing how premature exploitation or "
            "excessive persistent randomness affects sample coverage and policy mastery."
        ),
        "biological_analogy": (
            "Human fMRI studies (Daw et al., 2006) implicate the frontopolar prefrontal cortex "
            "(BA10) and intraparietal sulcus in exploratory choices, alongside locus coeruleus "
            "norepinephrine modulation (Aston-Jones & Cohen, 2005) that shifts neural gain between "
            "broad exploratory scanning and focused habitual exploitation."
        ),
        "limitations": (
            "Exponential ε-greedy exploration is completely undirected (pure coin-flip noise) and "
            "open-loop (depends only on episode count). Humans and animals instead perform directed, "
            "uncertainty-driven and curiosity-driven exploration, increasing exploration dynamically "
            "when the environment changes or when epistemic uncertainty is high."
        ),
    },
    {
        "title": "4. Value-Based Decision Making (Orbitofrontal Cortex)",
        "explanation": (
            "Value-based decision theory posits that agents map candidate actions in the current "
            "context to expected scalar subjective utilities on a common currency scale and select "
            "the highest-valued option."
        ),
        "dqn_relation": (
            "Our MLP Q-network maps the 4D CartPole state vector directly into two unbounded linear "
            "action values `[Q(s, left), Q(s, right)]`, selecting `argmax_a Q(s, a)` under greedy "
            "control. Our Stage 4 policy and Q-value landscapes visualize this learned decision "
            "boundary and action advantage `Q(right) − Q(left)` across state space."
        ),
        "biological_analogy": (
            "Single-unit recordings in primate orbitofrontal cortex (OFC) reveal neurons whose firing "
            "rates encode the expected economic value of offered goods independently of sensory "
            "identity or motor output (Padoa-Schioppa & Assad, 2006), providing a common value "
            "currency for downstream action comparison."
        ),
        "limitations": (
            "OFC value representations are strongly context-sensitive, adaptive to satiety and "
            "outcome devaluation, and tightly integrated with cognitive maps of task structure. By "
            "contrast, vanilla DQN caches static discounted scalar sums that even exhibit systematic "
            "maximization bias (~179 predicted vs. 100 theoretical maximum in our diagnostic) and "
            "cannot adapt immediately if reward contingencies suddenly invert."
        ),
    },
    {
        "title": "5. Model-Free vs. Model-Based Learning (Basal Ganglia vs. PFC)",
        "explanation": (
            "Model-free agents cache action values directly from experienced rewards for fast, "
            "low-compute execution, whereas model-based agents learn an internal transition model "
            "`P(s' | s, a)` to simulate future trajectories and plan flexibly."
        ),
        "dqn_relation": (
            "DQN is strictly model-free: it never estimates CartPole's rigid-body equations of motion "
            "(gravity, pole length, cart mass). Instead, forward inference requires a single cheap "
            "MLP pass (17,410 parameters), producing immediate reactive balancing once trained — but "
            "requiring hundreds of episodes of trial-and-error experience."
        ),
        "biological_analogy": (
            "Computational neuroscience models dual-system behavioral control as uncertainty-weighted "
            "competition between fast, habitual model-free loops in the dorsolateral striatum / basal "
            "ganglia and flexible, deliberative model-based planning in prefrontal and hippocampal "
            "circuits (Daw, Niv, & Dayan, 2005)."
        ),
        "limitations": (
            "Unlike mammalian brains that seamlessly arbitrate between model-based planning early in "
            "learning and basal-ganglia habits after overtraining (and revert to planning when task "
            "rules shift), vanilla DQN possesses no model-based planner at all. If CartPole's pole "
            "length, gravity, or action polarity were reversed, DQN would have to relearn slowly "
            "through fresh trial-and-error rather than mentally simulating the new physics."
        ),
    },
]
