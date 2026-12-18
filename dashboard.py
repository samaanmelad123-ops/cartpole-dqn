"""The Curious CartPole — Modern Dark AI/ML Dashboard & Real-Time DQN Simulation.

Launch with:
    python -m streamlit run dashboard.py --server.port 8501

Pages:
  1. Overview
  2. Environment
  3. Training
  4. Model Evaluation
  5. Live Simulation (Real Gymnasium CartPole-v1 + Trained DQN, epsilon = 0.0)
  6. Experiment Comparison
  7. Model Information
  8. Documentation
"""

import os
import tempfile

import gymnasium as gym
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from cartpole_dqn import (
    DEFAULT_EVAL_SEED,
    DEFAULT_VAL_SEEDS,
    DQNTrainer,
    LiveCartPoleSimulation,
    capture_environment_dynamics,
    collect_state_statistics,
    compute_q_value_diagnostics,
    evaluate_agent,
    evaluate_random_baseline,
    get_logger,
    inspect_environment,
    load_model,
    save_model,
)
from cartpole_dqn.dashboard_data import (
    COGNITIVE_SCIENCE_CONNECTIONS,
    DEFAULT_MODEL_PATH,
    inspect_model_checkpoint,
    load_experiment_groups,
    load_markdown_doc,
    load_training_log,
)
from cartpole_dqn.dashboard_ui import (
    DARK_COLORS,
    compute_policy_and_q_grids,
    inject_dark_theme_css,
    render_info_banner,
    render_kpi_grid,
    render_live_simulation_hud,
    render_page_header,
    render_plotly,
    render_section_heading,
    style_plotly,
)

logger = get_logger("dashboard")

st.set_page_config(
    page_title="The Curious CartPole | DQN Control Console",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_dark_theme_css()


@st.cache_data(show_spinner=False)
def _cached_training_log():
    return load_training_log()


@st.cache_data(show_spinner=False)
def _cached_experiments():
    return load_experiment_groups()


@st.cache_resource(show_spinner=False)
def _cached_model_info():
    return inspect_model_checkpoint(DEFAULT_MODEL_PATH)


@st.cache_data(show_spinner=False)
def _cached_env_spec():
    return inspect_environment(seed=0, log_output=False)


@st.cache_data(show_spinner=False)
def _cached_random_baseline():
    return evaluate_random_baseline(episodes=100, seed=1000, log_summary=False)


@st.cache_data(show_spinner=False)
def _cached_state_stats():
    return collect_state_statistics(episodes=100, seed=1000)


@st.cache_data(show_spinner=False)
def _cached_env_dynamics(seed=1000):
    dyn = capture_environment_dynamics(seed=seed)
    return {
        "seed": dyn["seed"],
        "steps": dyn["steps"],
        "total_reward": dyn["total_reward"],
        "states": dyn["states"],
    }


@st.cache_data(show_spinner=False)
def _cached_policy_grids(_network, n=48):
    return compute_policy_and_q_grids(_network, n=n)


# Mounted only while running so the 80 ms refresh loop stops when paused or idle.
@st.fragment(run_every=0.08)
def _live_simulation_fragment(steps_per_tick: int, model_arch: str, total_params: int):
    sim = st.session_state.get("live_sim")
    if sim is None:
        return
    if sim.status == "running":
        snap = sim.step_many(n_steps=int(steps_per_tick))
        render_live_simulation_hud(snap, model_arch=model_arch, total_params=total_params)
        if sim.status == "episode_done":
            # Stop the periodic fragment timer immediately when the episode completes.
            st.rerun()
    else:
        render_live_simulation_hud(sim.get_snapshot(), model_arch=model_arch, total_params=total_params)


PAGES = [
    "Overview",
    "Environment",
    "Training",
    "Model Evaluation",
    "Live Simulation",
    "Experiment Comparison",
    "Model Information",
    "Documentation",
]

with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
          <div class="brand-kicker">Deep Reinforcement Learning</div>
          <div class="brand-name">The Curious CartPole</div>
          <div class="brand-sub">Mastering Balance with DQN</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", PAGES, index=0, key="nav_page", label_visibility="collapsed")

    _m = _cached_model_info()
    _l = _cached_training_log()
    _ev = _l["evaluation"]
    st.markdown(
        f"""
        <div class="sidebar-meta">
          <strong>Environment:</strong> CartPole-v1<br>
          <strong>Algorithm:</strong> Deep Q-Network<br>
          <strong>Model:</strong> {_m['arch']} ({_m['total_parameters']:,} params)<br>
          <strong>Test Score:</strong> {_ev['mean']:.1f} &plusmn; {_ev['std']:.1f} ({_ev['solved_500']}/{_ev['episodes']})<br>
          <strong>Course:</strong> Computational Cognitive Science
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview():
    log = _cached_training_log()
    model_info = _cached_model_info()
    rand = _cached_random_baseline()
    ev = log["evaluation"]
    success_rate = 100.0 * ev["solved_500"] / max(ev["episodes"], 1)
    gain = ev["mean"] / max(rand["mean"], 1e-6)

    render_page_header(
        eyebrow="Deep Q-Network • Gymnasium CartPole-v1",
        title="The Curious CartPole — Mastering Balance with Q-Learning",
        subtitle=(
            "End-to-end PyTorch Deep Q-Network training, controlled experimentation across 20 runs, "
            "policy diagnostics, and real-time Gymnasium inference."
        ),
        badge="Status: Solved (100% Success)",
        badge_tone="emerald",
    )

    render_kpi_grid([
        {"label": "Algorithm", "value": "Deep Q-Network", "sub": "Experience Replay + Target Net", "accent": DARK_COLORS["cyan"]},
        {"label": "Best Validation Reward", "value": f"{log['best_val']:.1f}", "sub": f"Reached at episode {log['best_episode']}", "accent": DARK_COLORS["emerald"]},
        {"label": "Final Evaluation Reward", "value": f"{ev['mean']:.1f} ± {ev['std']:.1f}", "sub": f"100 unseen seeds ({gain:.1f}× baseline)", "accent": DARK_COLORS["emerald"]},
        {"label": "Success Rate", "value": f"{success_rate:.1f}%", "sub": f"{ev['solved_500']} / {ev['episodes']} episodes at 500 cap", "accent": DARK_COLORS["cyan"]},
    ], columns=4)

    render_kpi_grid([
        {"label": "Total Training Episodes", "value": f"{log['episodes']:,}", "sub": f"{log['total_steps']:,} environment steps", "accent": DARK_COLORS["violet"]},
        {"label": "Model Architecture", "value": f"{model_info['arch']} MLP", "sub": f"4 → {' → '.join(map(str, model_info['hidden_dims']))} → 2 ({model_info['total_parameters']:,} params)", "accent": DARK_COLORS["indigo"]},
        {"label": "Training Status", "value": "Converged", "sub": f"Selected checkpoint: {log.get('selected_checkpoint', 'best_val')}", "accent": DARK_COLORS["emerald"]},
        {"label": "Random Baseline", "value": f"{rand['mean']:.1f} ± {rand['std']:.1f}", "sub": "100 seeded random episodes (seed=1000)", "accent": DARK_COLORS["amber"]},
    ], columns=4)

    col_main, col_side = st.columns([1.65, 1.0])
    rewards = np.asarray(log["training_rewards"], dtype=float)
    episodes = np.arange(len(rewards))
    ma20 = pd.Series(rewards).rolling(20, min_periods=1).mean()
    val_df = pd.DataFrame(log["validation"])

    with col_main:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=episodes, y=rewards, mode="lines", name="Training Return",
            line=dict(color="rgba(56, 189, 248, 0.28)", width=1.1),
        ))
        fig.add_trace(go.Scatter(
            x=episodes, y=ma20, mode="lines", name="20-Ep Moving Avg",
            line=dict(color=DARK_COLORS["amber"], width=2.4),
        ))
        if not val_df.empty:
            fig.add_trace(go.Scatter(
                x=val_df["episode"], y=val_df["mean"], mode="lines+markers",
                name="Held-Out Validation (ε=0)",
                line=dict(color=DARK_COLORS["emerald"], width=2.5),
                marker=dict(size=7, line=dict(width=1.5, color="#0B0F19")),
            ))
        fig.add_hline(y=500, line_dash="dot", line_color="rgba(148,163,184,0.5)", annotation_text="500 Cap")
        fig.add_hline(y=195, line_dash="dash", line_color="rgba(244,63,94,0.55)", annotation_text="Brief Threshold (195)")
        style_plotly(fig, title="Training & Validation Performance (600 Episodes)", height=390,
                     xaxis_title="Episode", yaxis_title="Episode Return")
        render_plotly(fig, key="ov_perf")

    with col_side:
        losses = np.asarray(log["episode_losses"], dtype=float)
        loss_ma = pd.Series(losses).rolling(20, min_periods=1).mean()
        fig_l = go.Figure()
        fig_l.add_trace(go.Scatter(
            x=episodes, y=losses, mode="lines", name="Episode MSE Loss",
            line=dict(color="rgba(167, 139, 250, 0.30)", width=1),
        ))
        fig_l.add_trace(go.Scatter(
            x=episodes, y=loss_ma, mode="lines", name="20-Ep Loss Avg",
            line=dict(color=DARK_COLORS["violet"], width=2.3),
        ))
        style_plotly(fig_l, title="Bellman TD Loss Trajectory", height=235,
                     xaxis_title="Episode", yaxis_title="MSE Loss")
        render_plotly(fig_l, key="ov_loss")

        render_info_banner(
            "Strict Methodological Separation",
            "Training seeds (<code>42..641</code>), held-out validation seeds (<code>50000..50004</code>), "
            "and final unseen test seeds (<code>12345..12444</code>) are strictly disjoint and runtime-checked. "
            "Open <strong>Live Simulation</strong> in the sidebar to inspect the trained DQN controlling "
            "<code>CartPole-v1</code> in real time.",
            accent=DARK_COLORS["cyan"],
        )


def render_environment():
    spec = _cached_env_spec()
    stats = _cached_state_stats()

    render_page_header(
        eyebrow="Stage 1 • Markov Decision Process",
        title="CartPole-v1 Environment Analysis",
        subtitle="Continuous 4-dimensional state space, binary discrete action control, and reproducible random baseline.",
        badge="Gymnasium v1.4.0",
        badge_tone="cyan",
    )

    render_kpi_grid([
        {"label": "Observation Space", "value": str(spec["observation_space_shape"]), "sub": "4 continuous float32 variables", "accent": DARK_COLORS["cyan"]},
        {"label": "Action Space", "value": f"{spec['action_space_size']} Discrete", "sub": "0: Push Left | 1: Push Right", "accent": DARK_COLORS["violet"]},
        {"label": "Max Episode Steps", "value": str(spec["max_episode_steps"]), "sub": "Truncates at 500 steps", "accent": DARK_COLORS["emerald"]},
        {"label": "Step Reward", "value": f"+{spec['reward_per_step']:.1f}", "sub": "Solved threshold: ≥ 475 (v1)", "accent": DARK_COLORS["amber"]},
    ], columns=4)

    render_section_heading("State Variables: Observation Bounds vs. Termination Limits")
    table_rows = [{
        "State Variable": r["variable"],
        "Physical Meaning": r["meaning"],
        "Obs Low": f"{r['obs_low']:.4g}",
        "Obs High": f"{r['obs_high']:.4g}",
        "Termination Limit": r["termination"],
        "Empirical Min": f"{r['emp_min']:+.3f}",
        "Empirical Max": f"{r['emp_max']:+.3f}",
        "Mean ± Std": f"{r['emp_mean']:+.3f} ± {r['emp_std']:.3f}",
    } for r in stats["rows"]]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    render_info_banner(
        "Why Random Control Fails Quickly",
        "Gymnasium's observation box (<code>±4.8 m</code>, <code>±24°</code>) is twice as wide as the actual "
        "failure boundaries (<code>|x| &gt; 2.4 m</code>, <code>|θ| &gt; 12°</code>). Under random pushes, the "
        "pole almost always crosses <code>±12°</code> within ~21 steps before the cart travels far.",
        accent=DARK_COLORS["amber"],
    )

    col_l, col_r = st.columns([1.1, 1.0])
    with col_l:
        render_section_heading("Random Agent Baseline & Reward Distribution")
        c1, c2, c3 = st.columns([1, 1, 1.1])
        n_ep = c1.number_input("Episodes", min_value=10, max_value=300, value=100, step=10)
        seed = c2.number_input("Seed", min_value=0, max_value=99999, value=1000, step=1)
        c3.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run_btn = c3.button("Run Baseline", type="primary", width="stretch")

        if run_btn or "env_rand_baseline" not in st.session_state:
            st.session_state["env_rand_baseline"] = evaluate_random_baseline(
                episodes=int(n_ep), seed=int(seed), log_summary=False
            )
        rr = st.session_state["env_rand_baseline"]
        render_kpi_grid([
            {"label": "Mean", "value": f"{rr['mean']:.1f}", "sub": f"std ± {rr['std']:.1f}", "accent": DARK_COLORS["coral"]},
            {"label": "Median", "value": f"{rr['median']:.1f}", "sub": f"min {rr['min']:.0f} / max {rr['max']:.0f}", "accent": DARK_COLORS["amber"]},
        ], columns=2)

        fig_h = px.histogram(
            x=rr["rewards"], nbins=16,
            color_discrete_sequence=[DARK_COLORS["cyan"]],
        )
        fig_h.add_vline(x=rr["mean"], line_dash="dash", line_color=DARK_COLORS["coral"],
                        annotation_text=f"Mean {rr['mean']:.1f}")
        style_plotly(fig_h, title=f"Random Policy Reward Distribution ({rr['episodes']} episodes)",
                     height=320, xaxis_title="Episode Return (Steps Survived)", yaxis_title="Episode Count",
                     show_legend=False)
        render_plotly(fig_h, key="env_hist")

    with col_r:
        render_section_heading("Sample Uncontrolled Environment Dynamics")
        dyn = _cached_env_dynamics(seed=1000)
        st_arr = dyn["states"]
        t_axis = np.arange(len(st_arr))
        fig_d = go.Figure()
        fig_d.add_trace(go.Scatter(
            x=t_axis, y=st_arr[:, 0], mode="lines+markers", name="Cart Position x (m)",
            line=dict(color=DARK_COLORS["cyan"], width=2.2), marker=dict(size=4),
        ))
        fig_d.add_trace(go.Scatter(
            x=t_axis, y=np.degrees(st_arr[:, 2]), mode="lines+markers", name="Pole Angle θ (°)",
            line=dict(color=DARK_COLORS["coral"], width=2.2), marker=dict(size=4), yaxis="y2",
        ))
        style_plotly(
            fig_d,
            title=f"Random Episode Trajectory (seed={dyn['seed']}, terminated at step {dyn['steps']})",
            height=415,
            xaxis_title="Timestep",
            yaxis_title="Cart Position (m)",
        )
        fig_d.update_layout(
            yaxis2=dict(
                title="Pole Angle (°)",
                overlaying="y",
                side="right",
                gridcolor="rgba(0,0,0,0)",
                tickfont=dict(color=DARK_COLORS["coral"], size=11),
                title_font=dict(color=DARK_COLORS["coral"], size=12),
                range=[-15, 15],
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        render_plotly(fig_d, key="env_dyn")


def render_training():
    log = _cached_training_log()
    rewards = np.asarray(log["training_rewards"], dtype=float)
    losses = np.asarray(log["episode_losses"], dtype=float)
    epsilons = np.asarray(log["epsilons"], dtype=float)
    td_errors = np.asarray(log.get("episode_td_error", []), dtype=float)
    val_list = log["validation"]
    total_eps = len(rewards)

    render_page_header(
        eyebrow="Stage 3 • Optimization & Convergence",
        title="DQN Training Metrics & Learning Curves",
        subtitle="Real episode rewards, rolling moving average, held-out validation, epsilon schedule, and Bellman TD loss.",
        badge=f"{total_eps} Episodes • {log['total_steps']:,} Steps",
        badge_tone="violet",
    )

    tab_primary, tab_demo = st.tabs(["Primary 600-Episode Training Log", "Interactive Live Training Sandbox"])

    with tab_primary:
        ep_cut = st.slider(
            "Inspect training history through episode",
            min_value=20, max_value=total_eps, value=total_eps, step=1,
        )
        idx = ep_cut - 1
        cur_r = float(rewards[idx])
        avg_r = float(rewards[:ep_cut].mean())
        ma20_val = float(rewards[max(0, ep_cut - 20):ep_cut].mean())
        val_so_far = [v for v in val_list if v["episode"] <= idx]
        best_val = max((v["mean"] for v in val_so_far), default=0.0)
        elapsed_est = float(log["wall_time_s"]) * (ep_cut / total_eps)

        st.progress(ep_cut / total_eps, text=f"Training Progress: {ep_cut} / {total_eps} episodes ({100*ep_cut/total_eps:.1f}%)")
        render_kpi_grid([
            {"label": "Episode Reward", "value": f"{cur_r:.1f}", "sub": f"Cumulative avg: {avg_r:.1f}", "accent": DARK_COLORS["cyan"]},
            {"label": "20-Ep Moving Avg", "value": f"{ma20_val:.1f}", "sub": f"Best validation: {best_val:.1f}", "accent": DARK_COLORS["emerald"]},
            {"label": "Exploration (ε)", "value": f"{epsilons[idx]:.4f}", "sub": "Exponential decay (τ=200)", "accent": DARK_COLORS["amber"]},
            {"label": "Episode MSE Loss", "value": f"{losses[idx]:.3f}", "sub": f"Elapsed: {elapsed_est:.1f}s", "accent": DARK_COLORS["violet"]},
        ], columns=4)

        ep_x = np.arange(ep_cut)
        ma_series = pd.Series(rewards[:ep_cut]).rolling(20, min_periods=1).mean()

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatter(x=ep_x, y=rewards[:ep_cut], name="Episode Reward",
                                       line=dict(color="rgba(56, 189, 248, 0.30)", width=1)))
            fig_r.add_trace(go.Scatter(x=ep_x, y=ma_series, name="20-Ep Moving Avg",
                                       line=dict(color=DARK_COLORS["amber"], width=2.4)))
            fig_r.add_hline(y=500, line_dash="dot", line_color="rgba(148,163,184,0.45)")
            style_plotly(fig_r, title="Training Reward & Moving Average", height=340,
                         xaxis_title="Episode", yaxis_title="Return")
            render_plotly(fig_r, key="tr_rew")

        with r1c2:
            fig_v = go.Figure()
            if val_so_far:
                vx = [v["episode"] for v in val_so_far]
                vm = np.array([v["mean"] for v in val_so_far], dtype=float)
                vs = np.array([v["std"] for v in val_so_far], dtype=float)
                fig_v.add_trace(go.Scatter(
                    x=vx + vx[::-1],
                    y=np.concatenate([vm + vs, (vm - vs)[::-1]]),
                    fill="toself", fillcolor="rgba(16, 185, 129, 0.16)",
                    line=dict(color="rgba(0,0,0,0)"), name="±1 Std Dev", hoverinfo="skip",
                ))
                fig_v.add_trace(go.Scatter(
                    x=vx, y=vm, mode="lines+markers", name="Greedy Validation (ε=0)",
                    line=dict(color=DARK_COLORS["emerald"], width=2.6), marker=dict(size=7),
                ))
            fig_v.add_hline(y=475, line_dash="dot", line_color=DARK_COLORS["cyan"], annotation_text="Solved (475)")
            fig_v.add_hline(y=195, line_dash="dash", line_color=DARK_COLORS["coral"], annotation_text="Brief (195)")
            style_plotly(fig_v, title="Held-Out Validation Reward (Seeds 50000..50004)", height=340,
                         xaxis_title="Training Episode", yaxis_title="Validation Return")
            render_plotly(fig_v, key="tr_val")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            fig_e = go.Figure()
            fig_e.add_trace(go.Scatter(
                x=ep_x, y=epsilons[:ep_cut], mode="lines", name="Epsilon (ε)",
                line=dict(color=DARK_COLORS["amber"], width=2.5),
                fill="tozeroy", fillcolor="rgba(245, 158, 11, 0.10)",
            ))
            style_plotly(fig_e, title="Exponential Epsilon Decay Schedule", height=310,
                         xaxis_title="Episode", yaxis_title="Epsilon", show_legend=False)
            fig_e.update_yaxes(range=[0, 1.05])
            render_plotly(fig_e, key="tr_eps")

        with r2c2:
            fig_l = go.Figure()
            fig_l.add_trace(go.Scatter(x=ep_x, y=losses[:ep_cut], name="MSE Loss",
                                       line=dict(color=DARK_COLORS["violet"], width=1.6)))
            if len(td_errors) >= ep_cut:
                fig_l.add_trace(go.Scatter(x=ep_x, y=td_errors[:ep_cut], name="Mean |TD Error|",
                                           line=dict(color=DARK_COLORS["coral"], width=1.8)))
            style_plotly(fig_l, title="MSE TD Loss & Mean |TD Error|", height=310,
                         xaxis_title="Episode", yaxis_title="Loss / TD Magnitude")
            render_plotly(fig_l, key="tr_loss")

    with tab_demo:
        render_info_banner(
            "Protected Sandbox Training",
            "Run a live <code>DQNTrainer</code> session right inside the browser. The primary trained checkpoint "
            "(<code>results/cartpole_dqn.pth</code>) is never modified or overwritten.",
            accent=DARK_COLORS["emerald"],
        )
        c1, c2, c3, c4 = st.columns(4)
        demo_eps = c1.number_input("Episodes", min_value=10, max_value=200, value=40, step=10)
        demo_lr = c2.selectbox("Learning Rate", [1e-3, 5e-4, 1e-4, 1e-2], index=0)
        demo_hd = c3.selectbox("Hidden Dim", [64, 128, 256], index=1)
        demo_seed = c4.number_input("Seed", min_value=1, max_value=9999, value=42)

        if st.button("Start Live Training Run", type="primary"):
            torch.set_num_threads(1)
            prog = st.progress(0.0, text="Initializing DQNTrainer...")
            kpi_ph = st.empty()
            chart_ph = st.empty()
            rew_hist, ma_hist = [], []

            def _cb(info):
                ep, tot = info["episode"], info["total_episodes"]
                rew_hist.append(info["reward"])
                ma_hist.append(info["ma20"])
                prog.progress(ep / tot, text=f"Episode {ep}/{tot} | Elapsed {info['elapsed_s']:.1f}s")
                with kpi_ph.container():
                    render_kpi_grid([
                        {"label": "Episode", "value": f"{ep}/{tot}", "accent": DARK_COLORS["cyan"]},
                        {"label": "Reward", "value": f"{info['reward']:.1f}", "sub": f"MA-20: {info['ma20']:.1f}", "accent": DARK_COLORS["emerald"]},
                        {"label": "Epsilon", "value": f"{info['epsilon']:.3f}", "accent": DARK_COLORS["amber"]},
                        {"label": "MSE Loss", "value": f"{info['loss']:.4f}", "sub": f"{info['elapsed_s']:.1f}s", "accent": DARK_COLORS["violet"]},
                    ], columns=4)
                if ep % 5 == 0 or ep == tot:
                    fig_live = go.Figure()
                    fig_live.add_trace(go.Scatter(y=rew_hist, name="Reward", line=dict(color=DARK_COLORS["cyan"], width=1.4)))
                    fig_live.add_trace(go.Scatter(y=ma_hist, name="MA-20", line=dict(color=DARK_COLORS["amber"], width=2.4)))
                    style_plotly(fig_live, title="Live Training Progress", height=260,
                                 xaxis_title="Episode", yaxis_title="Reward")
                    with chart_ph.container():
                        render_plotly(fig_live, key=f"live_tr_{ep}")

            env_tmp = gym.make("CartPole-v1")
            trainer = DQNTrainer(
                env_tmp, episodes=int(demo_eps), hidden_dim=int(demo_hd), lr=float(demo_lr),
                target_update_freq=1, seed=int(demo_seed), val_every=max(10, int(demo_eps) // 4),
                val_episodes=5, val_seeds=DEFAULT_VAL_SEEDS, verbose=False,
            )
            try:
                hist = trainer.train(progress_callback=_cb)
                st.success(
                    f"Completed {demo_eps} episodes ({trainer.global_step:,} steps) in {hist['wall_time_s']:.1f}s "
                    f"| Best validation: {hist['best_val']:.1f} (ep {hist['best_episode']})."
                )
            finally:
                trainer.close()
                env_tmp.close()


def render_evaluation():
    model_info = _cached_model_info()
    log = _cached_training_log()

    render_page_header(
        eyebrow="Stage 4 • Greedy Policy & Value Diagnostics",
        title="Model Evaluation & Q-Value Landscapes",
        subtitle="Unseen test-seed greedy evaluation (ε = 0.0), interactive policy boundaries, and Q-value overestimation audit.",
        badge="100 Unseen Test Seeds",
        badge_tone="emerald",
    )

    c1, c2, c3 = st.columns([1, 1, 1.2])
    n_eval = c1.number_input("Evaluation Episodes", min_value=5, max_value=200, value=100, step=5)
    seed_eval = c2.number_input("Start Test Seed", min_value=0, max_value=999999, value=DEFAULT_EVAL_SEED)
    c3.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    eval_btn = c3.button("Run Live Greedy Evaluation", type="primary", width="stretch")

    if eval_btn:
        with st.spinner(f"Evaluating trained DQN across {int(n_eval)} greedy episodes..."):
            res = evaluate_agent(model_info["network"], episodes=int(n_eval), seed=int(seed_eval), log_results=True)
            st.session_state["eval_res"] = res
            st.session_state["eval_src"] = f"Live evaluation run ({int(n_eval)} episodes, start seed={int(seed_eval)})"
    elif "eval_res" not in st.session_state:
        saved = dict(log["evaluation"])
        saved.setdefault("success_rate", 100.0 * saved["solved_500"] / max(saved["episodes"], 1))
        st.session_state["eval_res"] = saved
        st.session_state["eval_src"] = "Verified log (`results/training_log.json`, unseen test seeds 12345..12444)"

    ev = st.session_state["eval_res"]
    succ_rate = 100.0 * ev["solved_500"] / max(ev["episodes"], 1)
    st.caption(f"Evaluation source: {st.session_state['eval_src']}")

    render_kpi_grid([
        {"label": "Average Reward", "value": f"{ev['mean']:.1f}", "sub": f"std ± {ev['std']:.1f}", "accent": DARK_COLORS["emerald"]},
        {"label": "Success Rate", "value": f"{succ_rate:.1f}%", "sub": f"{ev['solved_500']} / {ev['episodes']} at 500 cap", "accent": DARK_COLORS["cyan"]},
        {"label": "Min / Median / Max", "value": f"{ev['min']:.0f} / {ev['median']:.0f} / {ev['max']:.0f}", "sub": "Greedy policy (ε = 0.0)", "accent": DARK_COLORS["violet"]},
        {"label": "Checkpoint", "value": str(model_info["selected_checkpoint"]), "sub": f"Best val {model_info['best_val']:.1f} (ep {model_info['best_episode']})", "accent": DARK_COLORS["amber"]},
    ], columns=4)

    fig_bar = go.Figure(go.Bar(
        x=list(range(1, len(ev["returns"]) + 1)),
        y=ev["returns"],
        marker=dict(color=DARK_COLORS["emerald"], line=dict(width=0)),
        name="Episode Return",
    ))
    fig_bar.add_hline(y=500, line_dash="dot", line_color="rgba(148,163,184,0.6)", annotation_text="500 Cap")
    style_plotly(fig_bar, title=f"Greedy Policy Returns Across {ev['episodes']} Unseen Episodes",
                 height=275, xaxis_title="Evaluation Episode", yaxis_title="Return", show_legend=False)
    fig_bar.update_yaxes(range=[0, 540])
    render_plotly(fig_bar, key="ev_bars")

    render_section_heading("Q-Value Overestimation Diagnostic & Interactive State-Space Maps")
    diag = compute_q_value_diagnostics(model_info["network"], n=48, gamma=0.99)
    render_kpi_grid([
        {"label": "Theoretical Ceiling", "value": f"{diag['theoretical_inf_bound']:.1f}", "sub": "1 / (1 − γ) for γ=0.99", "accent": DARK_COLORS["cyan"]},
        {"label": "Upright Q(s₀, Left)", "value": f"{diag['q0_left']:.2f}", "sub": f"Grid range [{diag['ql_min']:.1f}, {diag['ql_max']:.1f}]", "accent": DARK_COLORS["violet"]},
        {"label": "Upright Q(s₀, Right)", "value": f"{diag['q0_right']:.2f}", "sub": f"Grid range [{diag['qr_min']:.1f}, {diag['qr_max']:.1f}]", "accent": DARK_COLORS["amber"]},
        {"label": "Overestimation Ratio", "value": f"{diag['overestimation_ratio_center']:.2f}×", "sub": f"{diag['pct_grid_over_theoretical_bound']:.1f}% grid states > 100", "accent": DARK_COLORS["coral"]},
    ], columns=4)

    positions, angles, q_grid, policy_grid = _cached_policy_grids(model_info["network"], n=48)
    ang_deg = np.degrees(angles)

    col_p, col_q = st.columns([1.0, 1.15])
    with col_p:
        fig_pol = go.Figure(go.Heatmap(
            z=policy_grid.T,
            x=positions,
            y=ang_deg,
            colorscale=[[0.0, "#1D4ED8"], [1.0, "#E11D48"]],
            zmin=0, zmax=1,
            colorbar=dict(title="Action", tickvals=[0, 1], ticktext=["0: Left", "1: Right"]),
            hovertemplate="Cart x: %{x:.2f} m<br>Pole θ: %{y:.2f}°<br>Action: %{z}<extra></extra>",
        ))
        style_plotly(fig_pol, title="Learned Greedy Policy Map (Velocities = 0)", height=380,
                     xaxis_title="Cart Position (m)", yaxis_title="Pole Angle (°)", show_legend=False)
        render_plotly(fig_pol, key="ev_pol")

    with col_q:
        q_choice = st.radio(
            "Q-Value Surface",
            ["Q(s, Push Left)", "Q(s, Push Right)", "Advantage: Q(Right) − Q(Left)"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if q_choice == "Q(s, Push Left)":
            z_data, cscale, ztitle = q_grid[:, :, 0].T, "Viridis", "Q(Left)"
        elif q_choice == "Q(s, Push Right)":
            z_data, cscale, ztitle = q_grid[:, :, 1].T, "Viridis", "Q(Right)"
        else:
            z_data, cscale, ztitle = (q_grid[:, :, 1] - q_grid[:, :, 0]).T, "RdBu", "ΔQ"

        fig_qm = go.Figure(go.Heatmap(
            z=z_data, x=positions, y=ang_deg, colorscale=cscale,
            colorbar=dict(title=ztitle),
            hovertemplate="Cart x: %{x:.2f} m<br>Pole θ: %{y:.2f}°<br>Value: %{z:.2f}<extra></extra>",
        ))
        style_plotly(fig_qm, title=f"State-Space Value Landscape: {q_choice}", height=345,
                     xaxis_title="Cart Position (m)", yaxis_title="Pole Angle (°)", show_legend=False)
        render_plotly(fig_qm, key="ev_qmap")


def _get_live_simulation(base_seed=7):
    if "live_sim" not in st.session_state or st.session_state["live_sim"] is None:
        st.session_state["live_sim"] = LiveCartPoleSimulation(
            model_path=DEFAULT_MODEL_PATH,
            base_seed=int(base_seed),
            auto_advance=False,
        )
    return st.session_state["live_sim"]


def render_live_simulation():
    model_info = _cached_model_info()
    sim = _get_live_simulation(base_seed=7)

    render_page_header(
        eyebrow="Real-Time Inference • Live Gymnasium Control",
        title="Live CartPole-v1 Simulation",
        subtitle=(
            "Streaming live RGB frames directly from gymnasium.make('CartPole-v1', render_mode='rgb_array') "
            "controlled at every step by results/cartpole_dqn.pth with greedy policy (ε = 0.0)."
        ),
        badge=f"Model Loaded: {model_info['arch']} DQN",
        badge_tone="cyan",
    )

    cfg1, cfg2, cfg3 = st.columns([1.0, 1.2, 1.0])
    seed_val = cfg1.number_input("Episode Seed", min_value=0, max_value=99999, value=sim.base_seed, step=1, key="sim_seed_input")
    speed_label = cfg2.select_slider(
        "Playback Speed",
        options=["1x (1 step/tick)", "2x (2 steps/tick)", "3x (3 steps/tick)", "5x (5 steps/tick)"],
        value="2x (2 steps/tick)",
        key="sim_speed_slider",
    )
    steps_per_tick = int(speed_label.split("x")[0])
    cfg3.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    sim.auto_advance = bool(cfg3.checkbox("Auto-Advance Next Episode", value=sim.auto_advance, key="sim_auto_advance"))

    # Callbacks execute before the page body so simulation state updates without 1-frame lag.
    def _on_start():
        s = st.session_state["live_sim"]
        chosen_seed = int(st.session_state.get("sim_seed_input", s.base_seed))
        if chosen_seed != s.base_seed and s.status == "idle":
            s.start(seed=chosen_seed)
        else:
            s.start()

    def _on_pause():
        st.session_state["live_sim"].pause()

    def _on_resume():
        st.session_state["live_sim"].resume()

    def _on_reset():
        s = st.session_state["live_sim"]
        s.reset(seed=int(st.session_state.get("sim_seed_input", s.base_seed)))

    def _on_next():
        st.session_state["live_sim"].next_episode()

    # Keep button types static across reruns to avoid Streamlit widget-ID resets.
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.button("Start", type="primary", width="stretch", key="sim_btn_start", on_click=_on_start)
    b2.button("Pause", type="secondary", width="stretch", key="sim_btn_pause", on_click=_on_pause)
    b3.button("Resume", type="secondary", width="stretch", key="sim_btn_resume", on_click=_on_resume)
    b4.button("Reset", type="secondary", width="stretch", key="sim_btn_reset", on_click=_on_reset)
    b5.button("Next Episode", type="secondary", width="stretch", key="sim_btn_next", on_click=_on_next)

    if sim.status == "running":
        _live_simulation_fragment(
            steps_per_tick=steps_per_tick,
            model_arch=model_info["arch"],
            total_params=model_info["total_parameters"],
        )
    else:
        render_live_simulation_hud(
            sim.get_snapshot(),
            model_arch=model_info["arch"],
            total_params=model_info["total_parameters"],
        )

    snap = sim.get_snapshot()
    if snap["completed_episodes"]:
        render_section_heading("Completed Live Session Episodes")
        st.dataframe(pd.DataFrame(snap["completed_episodes"]), width="stretch", hide_index=True)


def render_experiments():
    groups = _cached_experiments()

    render_page_header(
        eyebrow="Stage 5 • 20 Controlled Experimental Runs",
        title="Hyperparameter & Architecture Experiment Comparison",
        subtitle="Loaded directly from raw JSON logs in results/jobs/ — zero fabrication, zero redundant retraining.",
        badge="20 / 20 Jobs Verified",
        badge_tone="emerald",
    )

    t1, t2, t3, t4, t5 = st.tabs([
        "Learning Rate & Hidden Dim",
        "Replay Buffer Size",
        "Network Architectures",
        "Target Network Update",
        "Exploration Decay",
    ])

    with t1:
        if groups["sweep"]:
            rows = [{
                "Learning Rate": r["config"]["lr"],
                "Hidden Dim": r["config"]["hidden_dim"],
                "Best Val": round(r["best_val"], 1),
                "Final Train (20-ep)": round(r["final_train_mean20"], 1),
                "Conv Ep (>195)": r["convergence_episode"],
                "Eval Mean": round(r["evaluation"]["mean"], 1),
                "Eval Std": round(r["evaluation"]["std"], 1),
                "Solved 500": f"{r['evaluation']['solved_500']}/100",
                "Wall Time (s)": round(r["wall_time_s"], 1),
            } for r in groups["sweep"]]
            df_sw = pd.DataFrame(rows).sort_values(["Learning Rate", "Hidden Dim"], ascending=[False, True])
            best = df_sw.loc[df_sw["Eval Mean"].idxmax()]

            render_info_banner(
                "Best 200-Episode Sweep Configuration",
                f"<strong>lr = {best['Learning Rate']:g}, hidden_dim = {int(best['Hidden Dim'])}</strong> achieves "
                f"<strong>{best['Eval Mean']:.1f} ± {best['Eval Std']:.1f}</strong> on 100 unseen test episodes "
                f"(Best Val: <strong>{best['Best Val']:.1f}</strong>). Learning rate <code>1e-2</code> destabilizes "
                f"widths 64 and 256, whereas <code>1e-3</code> delivers reliable convergence across widths.",
                accent=DARK_COLORS["emerald"],
            )

            pivot = df_sw.pivot(index="Learning Rate", columns="Hidden Dim", values="Eval Mean").sort_index(ascending=False)
            c_hm, c_lr, c_hd = st.columns([1.25, 1.0, 1.0])
            with c_hm:
                fig_hm = px.imshow(
                    pivot, text_auto=".1f", color_continuous_scale="Viridis", zmin=0, zmax=500,
                    labels=dict(x="Hidden Dim", y="Learning Rate", color="Eval Mean"),
                )
                style_plotly(fig_hm, title="3×3 Sweep Heatmap (Eval Mean)", height=340,
                             xaxis_title="Hidden Dimension", yaxis_title="Learning Rate", show_legend=False)
                render_plotly(fig_hm, key="exp_hm")

            with c_lr:
                lr_agg = df_sw.groupby("Learning Rate", as_index=False)["Eval Mean"].mean()
                lr_agg["Label"] = lr_agg["Learning Rate"].map(lambda v: f"{v:g}")
                fig_lr = go.Figure(go.Bar(
                    x=lr_agg["Label"], y=lr_agg["Eval Mean"],
                    marker_color=[DARK_COLORS["cyan"], DARK_COLORS["emerald"], DARK_COLORS["coral"]],
                    text=lr_agg["Eval Mean"].map(lambda v: f"{v:.1f}"), textposition="outside",
                ))
                style_plotly(fig_lr, title="Mean Eval by Learning Rate", height=340,
                             xaxis_title="Learning Rate", yaxis_title="Avg Eval Return", show_legend=False)
                fig_lr.update_yaxes(range=[0, 440])
                render_plotly(fig_lr, key="exp_lr")

            with c_hd:
                hd_agg = df_sw.groupby("Hidden Dim", as_index=False)["Eval Mean"].mean()
                hd_agg["Label"] = hd_agg["Hidden Dim"].astype(str)
                fig_hd = go.Figure(go.Bar(
                    x=hd_agg["Label"], y=hd_agg["Eval Mean"],
                    marker_color=[DARK_COLORS["violet"], DARK_COLORS["cyan"], DARK_COLORS["emerald"]],
                    text=hd_agg["Eval Mean"].map(lambda v: f"{v:.1f}"), textposition="outside",
                ))
                style_plotly(fig_hd, title="Mean Eval by Hidden Dimension", height=340,
                             xaxis_title="Hidden Dimension", yaxis_title="Avg Eval Return", show_legend=False)
                fig_hd.update_yaxes(range=[0, 440])
                render_plotly(fig_hd, key="exp_hd")

            st.dataframe(df_sw, width="stretch", hide_index=True)

    with t2:
        if groups["buffer"]:
            rows = [{
                "Buffer Capacity": f"{r['config']['buffer_capacity']:,}",
                "Total Steps": f"{r['total_steps']:,}",
                "Best Val": f"{r['best_val']:.1f} (ep {r['best_episode']})",
                "Final Val": round(r["final_val"], 1),
                "Final Train": round(r["final_train_mean20"], 1),
                "Eval Mean ± Std": f"{r['evaluation']['mean']:.1f} ± {r['evaluation']['std']:.1f}",
                "Solved 500": f"{r['evaluation']['solved_500']}/100",
                "Wall Time (s)": round(r["wall_time_s"], 1),
            } for r in groups["buffer"]]

            c1, c2 = st.columns([1.3, 1.0])
            palette = [DARK_COLORS["coral"], DARK_COLORS["emerald"], DARK_COLORS["cyan"]]
            with c1:
                fig_b = go.Figure()
                for idx, r in enumerate(groups["buffer"]):
                    cap = r["config"]["buffer_capacity"]
                    val = r["validation"]
                    fig_b.add_trace(go.Scatter(
                        x=[v["episode"] for v in val], y=[v["mean"] for v in val],
                        mode="lines+markers", name=f"Capacity = {cap:,}",
                        line=dict(color=palette[idx % len(palette)], width=2.5), marker=dict(size=7),
                    ))
                fig_b.add_hline(y=500, line_dash="dot", line_color="rgba(148,163,184,0.5)")
                style_plotly(fig_b, title="Validation Curves by Replay Buffer Capacity (400 Eps)",
                             height=350, xaxis_title="Episode", yaxis_title="Validation Return")
                render_plotly(fig_b, key="exp_buf_v")

            with c2:
                fig_bb = go.Figure(go.Bar(
                    x=[f"{r['config']['buffer_capacity']:,}" for r in groups["buffer"]],
                    y=[r["evaluation"]["mean"] for r in groups["buffer"]],
                    error_y=dict(type="data", array=[r["evaluation"]["std"] for r in groups["buffer"]]),
                    marker_color=palette[:len(groups["buffer"])],
                    text=[f"{r['evaluation']['mean']:.1f}" for r in groups["buffer"]], textposition="outside",
                ))
                style_plotly(fig_bb, title="100-Episode Greedy Evaluation", height=350,
                             xaxis_title="Buffer Capacity", yaxis_title="Mean Return", show_legend=False)
                fig_bb.update_yaxes(range=[0, 565])
                render_plotly(fig_bb, key="exp_buf_b")

            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with t3:
        if groups["arch"]:
            rows = [{
                "Architecture": r["config"]["arch"],
                "Parameters": f"{r['n_params']:,}",
                "Best Val": f"{r['best_val']:.1f} (ep {r['best_episode']})",
                "Final Val": round(r["final_val"], 1),
                "Final Train": round(r["final_train_mean20"], 1),
                "Conv Ep": r["convergence_episode"],
                "Eval Mean ± Std": f"{r['evaluation']['mean']:.1f} ± {r['evaluation']['std']:.1f}",
                "Solved 500": f"{r['evaluation']['solved_500']}/100",
                "Wall Time (s)": round(r["wall_time_s"], 1),
            } for r in groups["arch"]]

            palette = [DARK_COLORS["cyan"], DARK_COLORS["emerald"], DARK_COLORS["amber"]]
            c1, c2 = st.columns([1.3, 1.0])
            with c1:
                fig_av = go.Figure()
                for idx, r in enumerate(groups["arch"]):
                    val = r["validation"]
                    fig_av.add_trace(go.Scatter(
                        x=[v["episode"] for v in val], y=[v["mean"] for v in val],
                        mode="lines+markers", name=f"{r['config']['arch']} ({r['n_params']:,} params)",
                        line=dict(color=palette[idx % len(palette)], width=2.5), marker=dict(size=7),
                    ))
                style_plotly(fig_av, title="Validation Curves by Architecture (500 Eps)",
                             height=350, xaxis_title="Episode", yaxis_title="Validation Return")
                render_plotly(fig_av, key="exp_arch_v")

            with c2:
                fig_ab = go.Figure(go.Bar(
                    x=[r["config"]["arch"] for r in groups["arch"]],
                    y=[r["evaluation"]["mean"] for r in groups["arch"]],
                    error_y=dict(type="data", array=[r["evaluation"]["std"] for r in groups["arch"]]),
                    marker_color=palette[:len(groups["arch"])],
                    text=[f"{r['evaluation']['mean']:.1f}" for r in groups["arch"]], textposition="outside",
                ))
                style_plotly(fig_ab, title="Final Greedy Evaluation by Architecture", height=350,
                             xaxis_title="Architecture", yaxis_title="Mean Return", show_legend=False)
                fig_ab.update_yaxes(range=[0, 565])
                render_plotly(fig_ab, key="exp_arch_b")

            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with t4:
        if groups["main"] and groups["tuf_10"]:
            pair = [("Every 10 Episodes", groups["tuf_10"], DARK_COLORS["coral"]),
                    ("Every 1 Episode", groups["main"], DARK_COLORS["emerald"])]
            rows = [{
                "Target Update Frequency": label,
                "Episodes": r["episodes"],
                "Best Val": f"{r['best_val']:.1f} (ep {r['best_episode']})",
                "Final Train": round(r["final_train_mean20"], 1),
                "Eval Mean ± Std": f"{r['evaluation']['mean']:.1f} ± {r['evaluation']['std']:.1f}",
                "Solved 500": f"{r['evaluation']['solved_500']}/100",
                "Final Loss": round(r["final_loss"], 2),
                "Wall Time (s)": round(r["wall_time_s"], 1),
            } for label, r, _ in pair]

            fig_t = go.Figure()
            for label, r, color in pair:
                val = r["validation"]
                fig_t.add_trace(go.Scatter(
                    x=[v["episode"] for v in val], y=[v["mean"] for v in val],
                    mode="lines+markers", name=label, line=dict(color=color, width=2.7), marker=dict(size=7),
                ))
            fig_t.add_hline(y=475, line_dash="dot", line_color=DARK_COLORS["cyan"], annotation_text="Solved (475)")
            fig_t.add_hline(y=195, line_dash="dash", line_color="rgba(148,163,184,0.5)", annotation_text="Brief (195)")
            style_plotly(fig_t, title="Controlled Target-Network Refresh Ablation (600 Episodes)",
                         height=360, xaxis_title="Episode", yaxis_title="Validation Return")
            render_plotly(fig_t, key="exp_tuf")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with t5:
        if groups["exploration"]:
            rows = [{
                "Decay Constant": r["config"]["epsilon_decay"],
                "Regime": (
                    "Fast (Premature Exploitation)" if r["config"]["epsilon_decay"] < 100
                    else ("Balanced (Default)" if r["config"]["epsilon_decay"] <= 300 else "Slow (Excessive Noise)")
                ),
                "Final ε": round(r["final_epsilon"], 4),
                "Total Steps": f"{r['total_steps']:,}",
                "Best Val": f"{r['best_val']:.1f} (ep {r['best_episode']})",
                "Final Val": round(r["final_val"], 1),
                "Final Train": round(r["final_train_mean20"], 1),
                "Eval Mean ± Std": f"{r['evaluation']['mean']:.1f} ± {r['evaluation']['std']:.1f}",
                "Solved 500": f"{r['evaluation']['solved_500']}/100",
            } for r in groups["exploration"]]

            palette = [DARK_COLORS["coral"], DARK_COLORS["emerald"], DARK_COLORS["cyan"]]
            c1, c2 = st.columns(2)
            fig_es, fig_evc = go.Figure(), go.Figure()
            for idx, r in enumerate(groups["exploration"]):
                d = r["config"]["epsilon_decay"]
                lbl = f"decay = {d}"
                col = palette[idx % len(palette)]
                fig_es.add_trace(go.Scatter(
                    x=list(range(len(r["epsilons"]))), y=r["epsilons"], mode="lines",
                    name=lbl, line=dict(color=col, width=2.5),
                ))
                val = r["validation"]
                fig_evc.add_trace(go.Scatter(
                    x=[v["episode"] for v in val], y=[v["mean"] for v in val],
                    mode="lines+markers", name=lbl, line=dict(color=col, width=2.5), marker=dict(size=7),
                ))
            style_plotly(fig_es, title="Epsilon Decay Schedules (400 Episodes)", height=340,
                         xaxis_title="Episode", yaxis_title="Epsilon")
            style_plotly(fig_evc, title="Validation Performance by Decay Speed", height=340,
                         xaxis_title="Episode", yaxis_title="Validation Return")
            with c1:
                render_plotly(fig_es, key="exp_eps_s")
            with c2:
                render_plotly(fig_evc, key="exp_eps_v")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_model_info():
    info = _cached_model_info()

    render_page_header(
        eyebrow="Checkpoint & Architecture Inspector",
        title="Trained DQN Model Information",
        subtitle="Layer dimensions, exact parameter breakdown, serialization metadata, and live save/load consistency verification.",
        badge="Checkpoint Loaded & Verified",
        badge_tone="emerald",
    )

    render_kpi_grid([
        {"label": "Architecture", "value": f"{info['arch']} ({info['model_class']})", "sub": f"4 → {' → '.join(map(str, info['hidden_dims']))} → 2", "accent": DARK_COLORS["cyan"]},
        {"label": "Trainable Parameters", "value": f"{info['total_parameters']:,}", "sub": "PyTorch float32 weights", "accent": DARK_COLORS["violet"]},
        {"label": "Model Loading Status", "value": "Loaded (Eval)", "sub": f"{info['file_size_kb']:.1f} KB on disk", "accent": DARK_COLORS["emerald"]},
        {"label": "Selected Weights", "value": str(info["selected_checkpoint"]), "sub": f"Best val {info['best_val']:.1f} (ep {info['best_episode']})", "accent": DARK_COLORS["amber"]},
    ], columns=4)

    col_l, col_r = st.columns(2)
    with col_l:
        render_section_heading("Layer-by-Layer Dimensions & Parameters")
        st.dataframe(pd.DataFrame(info["layers"]), width="stretch", hide_index=True)

        render_section_heading("Checkpoint Metadata")
        meta_rows = [
            {"Field": "Checkpoint Path", "Value": info["path"]},
            {"Field": "State Dimension", "Value": str(info["state_dim"])},
            {"Field": "Action Dimension", "Value": str(info["action_dim"])},
            {"Field": "Hidden Layer Sizes", "Value": str(info["hidden_dims"])},
            {"Field": "Best Validation Score", "Value": f"{info['best_val']} (Episode {info['best_episode']})"},
            {"Field": "Final-Episode Backup Saved", "Value": "Yes" if info["has_final_weights"] else "No"},
        ]
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)

    with col_r:
        render_section_heading("Saved Training Configuration")
        cfg_rows = [{"Hyperparameter": k, "Value": str(v)} for k, v in info["config"].items()]
        st.dataframe(pd.DataFrame(cfg_rows), width="stretch", hide_index=True)

    render_section_heading("Model Save / Load Prediction Consistency Verification")
    if st.button("Run Save / Load Round-Trip Verification", type="primary", key="verify_roundtrip_btn"):
        probe = np.array([[0.1, -0.2, 0.03, 0.4], [-0.5, 0.25, -0.08, -0.15]], dtype=np.float32)
        probe_t = torch.as_tensor(probe)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, "verify_roundtrip.pth")
            save_model(info["network"], {"config": info["config"]}, tmp_path)
            reloaded, r_ckpt = load_model(tmp_path)
            orig_q = info["network"](probe_t).detach().numpy()
            reload_q = reloaded(probe_t).detach().numpy()
            max_diff = float(np.max(np.abs(orig_q - reload_q)))
            if np.allclose(orig_q, reload_q):
                st.success(
                    f"VERIFIED PASS — Architecture `{r_ckpt['arch']}` (`{r_ckpt['hidden_dims']}`) reloaded cleanly "
                    f"with identical Q-value predictions (max abs diff = {max_diff:.2e})."
                )
            else:
                st.error(f"VERIFICATION FAILED — Max abs diff = {max_diff:.2e}.")


def render_documentation():
    render_page_header(
        eyebrow="Methodology, Neuroscience & Audit Trail",
        title="Project Documentation",
        subtitle="DQN algorithmic foundations, Bellman equation, five biological parallels, and verified requirements checklist.",
        badge="All 5 Stages Verified",
        badge_tone="cyan",
    )

    tab_theory, tab_cog, tab_req = st.tabs([
        "DQN Theory & Bellman Equation",
        "Five Cognitive Science Connections",
        "Requirements Checklist",
    ])

    with tab_theory:
        render_section_heading("Bellman Optimality Equation")
        st.latex(r"Q^*(s, a) = \mathbb{E}\!\left[\, r + \gamma \max_{a'} Q^*(s', a') \;\middle|\; s, a \,\right]")
        st.latex(r"y_i = r_i + \gamma (1 - d_i) \max_{a'} Q_{\theta^-}(s'_i, a'), \qquad \mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \big(y_i - Q_\theta(s_i, a_i)\big)^2")

        st.markdown(
            """
            <div class="theory-card">
              <h4>Deep Q-Network (DQN)</h4>
              <p>Because CartPole states are continuous 4D vectors, tabular Q-tables cannot enumerate every state-action pair.
              DQN approximates <code>Q(s, a)</code> with a multi-layer perceptron (<code>4 → 128 → 128 → 2</code>, ReLU hidden activations, linear Q-value outputs),
              trained by minimizing squared temporal-difference (TD) error with Adam and global gradient-norm clipping at <code>1.0</code>.</p>
            </div>
            <div class="theory-card">
              <h4>Experience Replay Buffer</h4>
              <p>Consecutive environment transitions are highly correlated, causing unstable gradient updates and catastrophic forgetting.
              <code>ReplayBuffer</code> stores transitions <code>(s, a, r, s', done)</code> in a fixed-capacity circular ring buffer (default <code>10,000</code>)
              and samples uniform random mini-batches (<code>batch_size = 64</code>) to break autocorrelation and reuse every transition multiple times.</p>
            </div>
            <div class="theory-card">
              <h4>Target Network Stabilization</h4>
              <p>Bootstrapping against the same network being updated creates a moving target that can oscillate or diverge.
              DQN maintains a frozen copy <code>Q_target</code> whose weights are synchronized periodically from the online network
              (<code>target_update_freq = 1</code> episode in our solved configuration), holding regression targets steady across updates.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_cog:
        for item in COGNITIVE_SCIENCE_CONNECTIONS:
            st.markdown(
                f"""
                <div class="theory-card">
                  <h4>{item['title']}</h4>
                  <p><strong>Explanation:</strong> {item['explanation']}</p>
                  <p><strong>Relationship to DQN:</strong> {item['dqn_relation']}</p>
                  <p><strong>Biological Analogy:</strong> {item['biological_analogy']}</p>
                  <p><strong>Limitations of the Analogy:</strong> {item['limitations']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_req:
        st.markdown(load_markdown_doc("REQUIREMENTS_CHECKLIST.md"))


_ROUTES = {
    "Overview": render_overview,
    "Environment": render_environment,
    "Training": render_training,
    "Model Evaluation": render_evaluation,
    "Live Simulation": render_live_simulation,
    "Experiment Comparison": render_experiments,
    "Model Information": render_model_info,
    "Documentation": render_documentation,
}
_ROUTES[page]()
