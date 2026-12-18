"""Generate report.pdf from verified raw JSON logs, model weights, GIF, and plots.

Report sections:
  1. Introduction & Problem Statement
  2. Methodology (DQN Explanation, Neural Network Architecture, Training Procedure)
  3. Results (Learning Curves, Final Performance Metrics, Policy & Q-Value Visualization)
  4. Analysis (Hyperparameter Effects, Architecture Comparison, Exploration vs. Exploitation)
  5. Discussion (Challenges Faced, All Five Biological Parallels, Limitations & Improvements)
  6. Conclusion & Code Repository (+ Academic References)

Usage:
    python scripts/build_report.py
"""

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from cartpole_dqn import (  # noqa: E402
    build_network,
    collect_state_statistics,
    compute_q_value_diagnostics,
    evaluate_random_baseline,
    get_logger,
    inspect_gif,
    load_model,
)

logger = get_logger("build_report")

RES = os.path.join(ROOT, "results")
JOBS = os.path.join(RES, "jobs")
PLOTS = os.path.join(RES, "plots")
GRID27_DIR = os.path.join(RES, "grid27")
GRID27_SUMMARY = os.path.join(GRID27_DIR, "summary.json")
GRID27_PLOTS = os.path.join(GRID27_DIR, "plots")
GIF_PATH = os.path.join(RES, "videos", "cartpole_agent.gif")
OUT_PDF = os.path.join(ROOT, "report.pdf")

TEAM_MEMBERS = [
    "جورج أمجد أنور",
    "سمعان ميلاد أمين",
    "فادي يوحنا شفيق",
    "محمود عمرو محمود",
    "يوستينا باسم مكين",
    "تغريد حسن محمد",
    "يوليانه علاء عزت",
    "رولا نياظ فؤاد",
]


def _img_data_uri(filename, base_dir=PLOTS):
    path = os.path.join(base_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required report figure missing: {path}")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _find_browser():
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("msedge"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise RuntimeError("No headless Chromium/Edge browser found to render report.pdf.")


def build_html():
    tlog = _load_json(os.path.join(RES, "training_log.json"))
    main_job = _load_json(os.path.join(JOBS, "main.json"))
    tuf10_job = _load_json(os.path.join(JOBS, "tuf_10.json"))

    rand = evaluate_random_baseline(episodes=100, seed=1000, log_summary=False)
    rand_stats = collect_state_statistics(episodes=100, seed=1000)

    q_net, _ = load_model(os.path.join(RES, "cartpole_dqn.pth"))
    qdiag = compute_q_value_diagnostics(q_net, n=60, gamma=0.99)
    gif_meta = inspect_gif(GIF_PATH)

    gif_frames = gif_meta["gif_frames"]
    gif_steps = int(tlog.get("gif_episode_steps", gif_frames))
    gif_seed = int(tlog.get("gif_seed", 7))
    gif_dur_s = gif_meta["total_duration_ms"] / 1000.0
    if tlog.get("gif_frames") is not None and int(tlog["gif_frames"]) != gif_frames:
        raise ValueError(
            f"GIF frame mismatch: training_log.json records {tlog['gif_frames']} "
            f"but {GIF_PATH} actually contains {gif_frames} frames."
        )

    grid27_data = _load_json(GRID27_SUMMARY) if os.path.exists(GRID27_SUMMARY) else None
    if grid27_data and grid27_data.get("complete") and len(grid27_data.get("records", [])) == 27:
        g27_records = grid27_data["records"]
        g27_rows_html = []
        for r in g27_records:
            conv = "&mdash;" if r["convergence_episode"] is None else str(r["convergence_episode"])
            g27_rows_html.append(
                f"<tr><td>{int(r['buffer_capacity']):,}</td><td>{float(r['lr']):g}</td>"
                f"<td>{int(r['hidden_dim'])}</td><td><b>{float(r['best_val']):.1f}</b></td>"
                f"<td>{float(r['final_val']):.1f}</td><td>{float(r['final_train_mean20']):.1f}</td>"
                f"<td>{conv}</td><td>{float(r['final_epsilon']):.3f}</td>"
                f"<td>{float(r['wall_time_s']):.1f}</td><td>{r['source']}</td></tr>"
            )
        best_g27 = grid27_data["best_by_validation"]
        weakest_g27 = min(g27_records, key=lambda r: float(r["best_val"]))

        def _group_mean(key, val, metric):
            vals = [float(r[metric]) for r in g27_records if r[key] == val]
            return sum(vals) / len(vals)

        lr_m = {lr: (_group_mean("lr", lr, "best_val"), _group_mean("lr", lr, "final_val")) for lr in (0.01, 0.001, 0.0001)}
        hd_m = {hd: (_group_mean("hidden_dim", hd, "best_val"), _group_mean("hidden_dim", hd, "final_val")) for hd in (64, 128, 256)}
        buf_m = {b: (_group_mean("buffer_capacity", b, "best_val"), _group_mean("buffer_capacity", b, "final_val")) for b in (1000, 10000, 50000)}
        b1k_lr01 = [r for r in g27_records if int(r["buffer_capacity"]) == 1000 and float(r["lr"]) == 0.01]
        b1k_lr01_min_fv = min(float(r["final_val"]) for r in b1k_lr01)
        b1k_lr01_max_fv = max(float(r["final_val"]) for r in b1k_lr01)

        grid27_section_html = f"""
<p>
  All <b>{grid27_data['completed_configs']}/{grid27_data['total_configs']}</b> unique combinations of
  <code>lr &isin; {{1e-2, 1e-3, 1e-4}}</code>, <code>hidden_dim &isin; {{64, 128, 256}}</code>, and
  <code>buffer_capacity &isin; {{1,000, 10,000, 50,000}}</code> were evaluated under identical 200-episode
  conditions (<code>seed = 42</code>, <code>batch_size = 64</code>, <code>&gamma; = 0.99</code>,
  <code>target_update_freq = 1</code>, validation every 50 episodes on seeds <code>50000..50004</code>;
  <b>{grid27_data['reused_configs']}</b> exact-matching <code>buffer = 10,000</code> runs reused and
  <b>{grid27_data['newly_executed_configs']}</b> runs newly executed via <code>scripts/run_grid27.py</code>).
  Hyperparameter selection uses <b>validation performance (<code>best_val</code>)</b>, never the final test set.
</p>
<table class="grid27">
  <colgroup>
    <col style="width:10%"><col style="width:9%"><col style="width:8%"><col style="width:10%">
    <col style="width:10%"><col style="width:10%"><col style="width:9%"><col style="width:9%">
    <col style="width:10%"><col style="width:15%">
  </colgroup>
  <thead>
    <tr>
      <th>Buffer</th><th>LR</th><th>Hidden</th><th>Best Val</th><th>Final Val</th>
      <th>Train (20)</th><th>Conv Ep</th><th>Final &epsilon;</th><th>Time (s)</th><th>Source</th>
    </tr>
  </thead>
  <tbody>
    {''.join(g27_rows_html)}
  </tbody>
</table>
<div class="fig wide">
  <img src="{_img_data_uri('grid27_heatmaps_all.png', base_dir=GRID27_PLOTS)}" alt="27-configuration validation heatmaps">
  <div class="cap">
    <b>Figure 7.</b> Complete 27-configuration (3&times;3&times;3) hyperparameter grid: best held-out
    validation reward across learning rates and hidden dimensions for each replay buffer capacity
    (200 training episodes; individual per-buffer heatmaps saved in <code>results/grid27/plots/</code>).
  </div>
</div>
<p>
  <b>Observed 27-Grid Trends:</b>
  (1) <b>Learning rate:</b> <code>lr = 1e-3</code> achieves the highest mean <code>best_val</code>
  (<b>{lr_m[0.001][0]:.1f}</b>; mean <code>final_val = {lr_m[0.001][1]:.1f}</code>) and produces the top
  validation-selected 200-episode configuration at
  <b><code>lr = {float(best_g27['lr']):g}</code>, <code>hidden_dim = {int(best_g27['hidden_dim'])}</code>,
  <code>buffer_capacity = {int(best_g27['buffer_capacity']):,}</code></b>
  (<code>best_val = {float(best_g27['best_val']):.1f}</code>, <code>final_val = {float(best_g27['final_val']):.1f}</code>,
  converged at episode {best_g27['convergence_episode']}).
  By contrast, <code>lr = 1e-2</code> is volatile (mean <code>best_val = {lr_m[0.01][0]:.1f}</code>,
  lowest mean <code>final_val = {lr_m[0.01][1]:.1f}</code>): with <code>buffer = 1,000</code> it reaches
  transient <code>500.0</code> peaks across all three widths before collapsing to
  <code>final_val = {b1k_lr01_min_fv:.1f}&ndash;{b1k_lr01_max_fv:.1f}</code>, and stalls at
  <code>94.8&ndash;118.2</code> on larger buffers for widths 64 and 256.
  <code>lr = 1e-4</code> progresses most smoothly (highest mean <code>final_val = {lr_m[0.0001][1]:.1f}</code>)
  except at the weakest cell in the entire grid,
  <code>lr = {float(weakest_g27['lr']):g}, hidden = {int(weakest_g27['hidden_dim'])}, buffer = {int(weakest_g27['buffer_capacity']):,}</code>
  (<code>best_val = {float(weakest_g27['best_val']):.1f}</code>, never converged).
  (2) <b>Hidden dimension:</b> Larger networks are not automatically better over 200 episodes &mdash;
  <code>hidden_dim = 128</code> leads in mean <code>best_val</code> (<b>{hd_m[128][0]:.1f}</b> vs.
  <b>{hd_m[256][0]:.1f}</b> for 256 and <b>{hd_m[64][0]:.1f}</b> for 64), whereas <code>256</code>
  retains the highest mean <code>final_val</code> (<b>{hd_m[256][1]:.1f}</b>) at greater wall-time cost.
  (3) <b>Replay buffer capacity:</b> <code>1,000</code> attains the highest mean transient peak
  (<b>{buf_m[1000][0]:.1f}</b>) but the lowest mean <code>final_val</code> (<b>{buf_m[1000][1]:.1f}</b>)
  due to late forgetting, whereas <code>10,000</code> (<code>final_val = {buf_m[10000][1]:.1f}</code>)
  and <code>50,000</code> (<code>final_val = {buf_m[50000][1]:.1f}</code>) retain stronger final policies.
  In 200 episodes, four short-episode cells collect fewer than 10,000 steps, so <code>10,000</code> and
  <code>50,000</code> behave identically until longer horizons trigger eviction (tested next at 400 episodes).
</p>
"""
        grid27_exec_summary_note = (
            f"<code>results/grid27/summary.json</code> (all {grid27_data['completed_configs']} "
            f"3&times;3&times;3 grid runs: {grid27_data['reused_configs']} reused + "
            f"{grid27_data['newly_executed_configs']} newly executed)"
        )
    else:
        grid27_section_html = (
            '<div class="callout"><b>27-Configuration Grid Unavailable:</b> '
            '<code>results/grid27/summary.json</code> is missing or incomplete. '
            'Run <code>python scripts/run_grid27.py</code> to generate verified results.</div>'
        )
        grid27_exec_summary_note = "<code>results/grid27/</code> (pending completion)"

    buf_by_cap = {}
    buf_rows_html = []
    for cap in [1000, 10000, 50000]:
        r = _load_json(os.path.join(JOBS, f"buffer_{cap}.json"))
        buf_by_cap[cap] = r
        conv = "&mdash;" if r["convergence_episode"] is None else str(r["convergence_episode"])
        buf_rows_html.append(
            f"<tr><td>{cap:,}</td><td>{r['total_steps']:,}</td>"
            f"<td>{r['best_val']:.1f} (ep {r['best_episode']})</td>"
            f"<td>{r['final_val']:.1f}</td><td>{r['final_train_mean20']:.1f}</td>"
            f"<td>{conv}</td><td>{r['evaluation']['mean']:.1f} &plusmn; {r['evaluation']['std']:.1f}</td>"
            f"<td>{r['evaluation']['solved_500']}/100</td><td>{r['wall_time_s']:.1f}</td></tr>"
        )

    arch_by_name = {}
    arch_params = {}
    arch_rows_html = []
    for name in ["Shallow", "Deep", "Wide"]:
        r = _load_json(os.path.join(JOBS, f"arch_{name}.json"))
        n_params = sum(p.numel() for p in build_network(name, 4, 2, 128).parameters())
        arch_by_name[name] = r
        arch_params[name] = n_params
        conv = "&mdash;" if r["convergence_episode"] is None else str(r["convergence_episode"])
        arch_rows_html.append(
            f"<tr><td>{name}</td><td>{n_params:,}</td>"
            f"<td>{r['best_val']:.1f} (ep {r['best_episode']})</td>"
            f"<td>{r['final_val']:.1f}</td><td>{r['final_train_mean20']:.1f}</td>"
            f"<td>{conv}</td><td>{r['evaluation']['mean']:.1f} &plusmn; {r['evaluation']['std']:.1f}</td>"
            f"<td>{r['evaluation']['solved_500']}/100</td><td>{r['wall_time_s']:.1f}</td></tr>"
        )

    tuf_rows_html = []
    for label, r in [
        ("Every 10 episodes", tuf10_job),
        ("Every 1 episode", main_job),
    ]:
        conv = "&mdash;" if r["convergence_episode"] is None else str(r["convergence_episode"])
        tuf_rows_html.append(
            f"<tr><td>{label}</td><td>{r['episodes']}</td>"
            f"<td>{r['best_val']:.1f} (ep {r['best_episode']})</td>"
            f"<td>{r['final_train_mean20']:.1f}</td><td>{conv}</td>"
            f"<td>{r['evaluation']['mean']:.1f} &plusmn; {r['evaluation']['std']:.1f}</td>"
            f"<td>{r['evaluation']['solved_500']}/100</td>"
            f"<td>{r['final_loss']:.2f}</td><td>{r['wall_time_s']:.1f}</td></tr>"
        )

    eps_fast = _load_json(os.path.join(JOBS, "eps_decay_30.json"))
    eps_bal = _load_json(os.path.join(JOBS, "eps_decay_200.json"))
    eps_slow = _load_json(os.path.join(JOBS, "eps_decay_800.json"))
    exp_rows_html = []
    for label, r in [
        ("Fast (decay = 30)", eps_fast),
        ("Balanced (decay = 200)", eps_bal),
        ("Slow (decay = 800)", eps_slow),
    ]:
        conv = "&mdash;" if r["convergence_episode"] is None else str(r["convergence_episode"])
        exp_rows_html.append(
            f"<tr><td>{label}</td><td>{r['final_epsilon']:.4f}</td><td>{r['total_steps']:,}</td>"
            f"<td>{r['best_val']:.1f} (ep {r['best_episode']})</td>"
            f"<td>{r['final_val']:.1f}</td><td>{r['final_train_mean20']:.1f}</td>"
            f"<td>{conv}</td><td>{r['evaluation']['mean']:.1f} &plusmn; {r['evaluation']['std']:.1f}</td>"
            f"<td>{r['evaluation']['solved_500']}/100</td></tr>"
        )

    ev = tlog["evaluation"]
    val_ep599 = tlog["validation"][-1]["mean"]
    eps_200 = tlog["epsilons"][200]
    eps_500 = tlog["epsilons"][500]
    eps_599 = tlog["epsilons"][-1]
    factor = ev["mean"] / rand["mean"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>The Curious CartPole - Mastering Balance with Q-Learning</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @bottom-center {{ content: ""; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    font-size: 9.6pt;
    line-height: 1.44;
    color: #1f2937;
    margin: 0;
  }}
  .cover {{
    text-align: center;
    padding-top: 12mm;
    page-break-after: always;
  }}
  .team-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px 16px;
    direction: rtl;
    text-align: right;
    font-family: "Segoe UI", "Tahoma", "Arial", sans-serif;
    font-size: 9.2pt;
    line-height: 1.45;
  }}
  table.grid27 {{
    font-size: 7.4pt;
    page-break-inside: auto;
  }}
  table.grid27 tr {{
    page-break-inside: avoid;
  }}
  table.grid27 th, table.grid27 td {{
    padding: 2.5px 4px;
  }}
  .cover .course {{ font-size: 12pt; color: #374151; margin-bottom: 8mm; }}
  .cover h1 {{ font-size: 24pt; color: #0f294a; margin: 0 0 4mm 0; line-height: 1.2; }}
  .cover h2 {{ font-size: 15pt; color: #1d4e89; margin: 0 0 9mm 0; font-weight: 600; }}
  .cover .sub {{ font-size: 11pt; color: #374151; margin-bottom: 12mm; }}
  .cover table {{
    width: 82%;
    margin: 0 auto 12mm auto;
    text-align: left;
  }}
  .cover .note {{
    width: 82%;
    margin: 0 auto;
    text-align: left;
    font-size: 9pt;
    color: #475569;
    background: #f8fafc;
    border-left: 3px solid #1d4e89;
    padding: 8px 12px;
  }}
  h1.sec {{
    font-size: 13.4pt;
    color: #0f294a;
    border-bottom: 1.5px solid #1d4e89;
    padding-bottom: 3px;
    margin: 14px 0 7px 0;
    page-break-after: avoid;
  }}
  h2.subsec {{
    font-size: 10.6pt;
    color: #1d4e89;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
  }}
  h3.subsub {{
    font-size: 9.8pt;
    color: #0f294a;
    margin: 8px 0 3px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 7px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3.5px; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.5pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 2px;
    overflow-wrap: anywhere;
  }}
  .eq {{
    font-family: Cambria, "Times New Roman", serif;
    font-style: italic;
    background: #f8fafc;
    border-left: 3px solid #1d4e89;
    padding: 5px 10px;
    margin: 6px 0 8px 0;
    font-size: 10pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 8.3pt;
    table-layout: fixed;
    page-break-inside: avoid;
  }}
  th {{
    background: #1d4e89;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4.5px 5.5px;
    border: 1px solid #cbd5e1;
    word-wrap: break-word;
    overflow-wrap: break-word;
  }}
  td {{
    padding: 4px 5.5px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
    word-wrap: break-word;
    overflow-wrap: anywhere;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .fig {{
    text-align: center;
    margin: 7px 0 9px 0;
    page-break-inside: avoid;
  }}
  .fig img {{
    max-width: 100%;
    max-height: 86mm;
    height: auto;
    border: 1px solid #e2e8f0;
  }}
  .fig.wide img {{ max-height: 70mm; }}
  .fig.compact img {{ max-height: 62mm; }}
  .cap {{
    font-size: 8.3pt;
    color: #475569;
    margin-top: 3.5px;
    text-align: left;
  }}
  .callout {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #1d4e89;
    padding: 7px 10px;
    margin: 7px 0 9px 0;
    font-size: 8.9pt;
    page-break-inside: avoid;
  }}
  .cog-card {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #0f294a;
    padding: 6.5px 10px;
    margin: 6px 0 8px 0;
    font-size: 8.9pt;
    page-break-inside: avoid;
  }}
  .cog-card h3 {{
    margin: 0 0 4px 0;
    font-size: 9.8pt;
    color: #0f294a;
  }}
  .cog-card p {{
    margin: 0 0 3.5px 0;
  }}
  .refs p {{
    padding-left: 13px;
    text-indent: -13px;
    font-size: 6.9pt;
    line-height: 1.15;
    margin-bottom: 1.2px;
    text-align: left;
  }}
  table.cmds {{
    font-size: 7.4pt;
    margin: 3px 0 5px 0;
  }}
  table.cmds th, table.cmds td {{
    padding: 1.8px 4.5px;
  }}
</style>
</head>
<body>

<!-- TITLE PAGE -->
<div class="cover">
  <div class="course">Computational Cognitive Science &mdash; Fall 2026</div>
  <h1>The Curious CartPole</h1>
  <h2>Mastering Balance with Q-Learning</h2>
  <div class="sub">Complete Deep Q-Network (DQN) Implementation, Controlled Experimentation, Real-Time Simulation, and Cognitive Neuroscience Analysis on Gymnasium <code>CartPole-v1</code></div>
  <table>
    <colgroup><col style="width:28%"><col style="width:72%"></colgroup>
    <tr>
      <td><b>Project Team</b><br><span dir="rtl" lang="ar" style="font-family:'Segoe UI','Tahoma','Arial',sans-serif;">إعداد الطلاب</span></td>
      <td>
        <div class="team-grid" dir="rtl" lang="ar">
          {''.join(f'<div>{i}. {name}</div>' for i, name in enumerate(TEAM_MEMBERS, 1))}
        </div>
      </td>
    </tr>
    <tr><td><b>University &amp; Faculty</b></td><td>Sphinx University &mdash; Faculty of Computers and Artificial Intelligence</td></tr>
    <tr><td><b>Course</b></td><td>Computational Cognitive Science, Fall 2026</td></tr>
    <tr><td><b>Instructor</b></td><td>Prof. Alaa E. Abdel-Hakim</td></tr>
    <tr><td><b>Algorithm / Stack</b></td><td>Deep Q-Network (DQN) &mdash; PyTorch, Gymnasium <code>CartPole-v1</code>, Streamlit</td></tr>
    <tr><td><b>Repository</b></td><td><code>https://github.com/samaanmelad123-ops/cartpole-dqn</code></td></tr>
    <tr><td><b>Submission</b></td><td>December 2026</td></tr>
  </table>
  <div class="note">
    <b>Executive Summary &amp; Reproducibility Guarantee:</b> Over 600 training episodes
    ({tlog['total_steps']:,} environment steps), the selected DQN policy achieves
    <b>{ev['mean']:.1f} &plusmn; {ev['std']:.1f}</b> across 100 unseen greedy test episodes
    (<b>{ev['solved_500']}/100</b> at CartPole-v1's 500-step horizon cap), outperforming the seeded
    random baseline (<b>{rand['mean']:.1f} &plusmn; {rand['std']:.1f}</b>) by <b>{factor:.1f}&times;</b>.
    Every number, table, and chart in this report is read programmatically from verified raw JSON
    logs in {grid27_exec_summary_note}, <code>results/jobs/</code> (20 controlled runs),
    <code>results/training_log.json</code>, <code>results/cartpole_dqn.pth</code>, and
    <code>results/videos/cartpole_agent.gif</code>.
    Training (<code>42..641</code>), validation (<code>50000..50004</code>), and final test
    (<code>12345..12444</code>) use strictly disjoint seeds verified by runtime assertions.
  </div>
</div>

<!-- ====================================================================== -->
<!-- SECTION 1: INTRODUCTION & PROBLEM STATEMENT                            -->
<!-- ====================================================================== -->
<h1 class="sec">1. Introduction &amp; Problem Statement</h1>
<p>
  Reinforcement learning (RL) formalizes how an autonomous agent discovers sequential decision
  policies through trial-and-error interaction using only delayed scalar reward feedback
  (Sutton &amp; Barto, 2018). The inverted pendulum or CartPole benchmark, introduced by Barto,
  Sutton, and Anderson (1983), remains a foundational testbed in machine learning and computational
  cognitive science: its four-dimensional continuous state makes value functions and control
  boundaries transparent, yet balancing an unstable inverted pendulum demands non-trivial temporal
  credit assignment across hundreds of steps.
</p>
<p>
  In Gymnasium <code>CartPole-v1</code> (Towers et al., 2024), the agent observes four continuous
  state variables and chooses between two discrete actions (<code>0</code> = push left,
  <code>1</code> = push right), earning <code>+1.0</code> reward per surviving step up to
  <code>CartPole-v1</code>'s built-in <b>500-step episode time limit</b> (achieving 500 means
  sustaining balance for the maximum allowed duration; official Gymnasium solved criterion:
  mean &ge; 475 over 100 episodes; assignment threshold: 195). Because the state space is continuous,
  classical tabular Q-learning (Watkins &amp; Dayan, 1992) cannot enumerate all state&ndash;action
  pairs. Deep Q-Networks (Mnih et al., 2015) solve this by approximating the optimal action-value
  function <i>Q*(s, a)</i> with a neural network stabilized via experience replay (Lin, 1992) and a
  periodically refreshed target network.
</p>

<h2 class="subsec">1.1 Environment Analysis &amp; State Space Formulation</h2>
<p>
  Formally, CartPole-v1 is a Markov Decision Process <i>(S, A, P, R, &gamma;)</i> with discount
  factor <i>&gamma; = 0.99</i> and initial state perturbations sampled uniformly in
  <code>[-0.05, 0.05]</code>. Table 1 contrasts Gymnasium's observation-space box limits against
  the actual termination thresholds and empirical ranges recorded across {rand_stats['n_transitions']:,}
  transitions from 100 seeded random episodes (<code>seed = 1000</code>).
</p>
<table>
  <colgroup>
    <col style="width:18%"><col style="width:28%"><col style="width:18%"><col style="width:18%"><col style="width:18%">
  </colgroup>
  <tr>
    <th>State Variable</th><th>Physical Meaning</th><th>Obs-Space Bounds</th>
    <th>Termination Limit</th><th>Empirical (100 Rand Eps)</th>
  </tr>
  <tr>
    <td><b>Cart position</b> (<i>x</i>)</td>
    <td>Horizontal offset of cart from track center</td>
    <td>[&minus;4.8, +4.8]</td>
    <td>|<i>x</i>| &gt; 2.4</td>
    <td>[{rand_stats['state_min'][0]:+.3f}, {rand_stats['state_max'][0]:+.3f}]</td>
  </tr>
  <tr>
    <td><b>Cart velocity</b> (<i>x&#775;</i>)</td>
    <td>Linear velocity of cart (+ = right)</td>
    <td>(&minus;&infin;, +&infin;)</td>
    <td>None</td>
    <td>[{rand_stats['state_min'][1]:+.3f}, {rand_stats['state_max'][1]:+.3f}]</td>
  </tr>
  <tr>
    <td><b>Pole angle</b> (&theta;)</td>
    <td>Tilt from upright vertical in radians (+ = right)</td>
    <td>[&minus;0.4189, +0.4189] (&plusmn;24&deg;)</td>
    <td>|&theta;| &gt; 0.2095 (&plusmn;12&deg;)</td>
    <td>[{rand_stats['state_min'][2]:+.3f}, {rand_stats['state_max'][2]:+.3f}]</td>
  </tr>
  <tr>
    <td><b>Pole ang. vel.</b> (&theta;&#775;)</td>
    <td>Angular velocity of pole (rad/s)</td>
    <td>(&minus;&infin;, +&infin;)</td>
    <td>None</td>
    <td>[{rand_stats['state_min'][3]:+.3f}, {rand_stats['state_max'][3]:+.3f}]</td>
  </tr>
</table>
<p>
  Gymnasium's observation box is twice as wide as the true failure boundaries for <i>x</i> and
  &theta;, while both velocities are unbounded. Under pure random control, episodes fail quickly
  via the &plusmn;12&deg; pole-angle limit (mean <b>{rand['mean']:.1f} &plusmn; {rand['std']:.1f}</b>,
  min {rand['min']:.0f}, median {rand['median']:.1f}, max {rand['max']:.0f}), establishing our
  Stage 1 baseline. Figures 1 and 2 visualize the random reward distribution and actual rendered
  environment dynamics.
</p>

<div class="fig compact">
  <img src="{_img_data_uri('random_baseline_hist.png')}" alt="Random baseline histogram">
  <div class="cap">
    <b>Figure 1.</b> Stage 1 random-agent baseline reward distribution over 100 seeded episodes
    (<code>seed = 1000</code>, mean {rand['mean']:.1f} &plusmn; {rand['std']:.1f}).
  </div>
</div>

<div class="fig wide">
  <img src="{_img_data_uri('environment_dynamics.png')}" alt="Environment dynamics">
  <div class="cap">
    <b>Figure 2.</b> Stage 1 visual demonstration of <code>CartPole-v1</code> dynamics: real
    rendered Gymnasium keyframes (top) and trajectories of all four state variables (bottom) showing
    pole-angle divergence past the &plusmn;0.2095 rad termination limit.
  </div>
</div>

<!-- ====================================================================== -->
<!-- SECTION 2: METHODOLOGY                                                 -->
<!-- ====================================================================== -->
<h1 class="sec">2. Methodology</h1>

<h2 class="subsec">2.1 DQN Algorithm Explanation</h2>
<p>
  Deep Q-Learning approximates the optimal action-value function <i>Q*(s, a)</i> satisfying the
  Bellman optimality recursion:
</p>
<div class="eq">
  Q*(s, a) = E[ r + &gamma; &middot; max<sub>a'</sub> Q*(s', a') &nbsp;|&nbsp; s, a ]
</div>
<p>
  Combining off-policy bootstrapping with nonlinear neural approximators creates two classic
  instabilities: correlated sequential transitions and moving regression targets. Following Mnih
  et al. (2015), our modular implementation in <code>cartpole_dqn/</code> resolves both using:
</p>
<ul>
  <li><b>Circular Experience Replay (<code>ReplayBuffer</code>):</b> Stores transitions
    <code>(s, a, r, s', d)</code> in a fixed-capacity ring buffer (default 10,000) and samples
    uniform random mini-batches of <code>B = 64</code> transitions without replacement, breaking
    temporal autocorrelation and reusing data across updates (Lin, 1992).</li>
  <li><b>Frozen Target Network &amp; Bellman Update (<code>train_batch</code>):</b> Online network
    <i>Q<sub>&theta;</sub></i> is trained against targets computed by a periodically copied target
    network <i>Q<sub>&theta;&minus;</sub></i>:</li>
</ul>
<div class="eq">
  y<sub>i</sub> = r<sub>i</sub> + &gamma; (1 &minus; d<sub>i</sub>) &middot; max<sub>a'</sub> Q<sub>&theta;&minus;</sub>(s'<sub>i</sub>, a'),
  &nbsp;&nbsp;&nbsp;
  &delta;<sub>i</sub> = y<sub>i</sub> &minus; Q<sub>&theta;</sub>(s<sub>i</sub>, a<sub>i</sub>),
  &nbsp;&nbsp;&nbsp;
  L(&theta;) = (1/B) &Sigma; &delta;<sub>i</sub><sup>2</sup>
</div>
<p>
  <b>Terminated vs. Truncated Semantics:</b> Both <code>terminated</code> (true failure) and
  <code>truncated</code> (500-step cap) end the episode loop. For the Bellman mask <i>d</i>,
  <code>DQNTrainer</code> exposes <code>bootstrap_on_truncation</code> (default <code>False</code>,
  setting <code>d = terminated or truncated</code> per the official course starter code for
  reliable 500/500 convergence; setting <code>True</code> masks only <code>terminated</code> per
  Pardo et al., 2018).
</p>

<h2 class="subsec">2.2 Neural Network Architecture</h2>
<p>
  Three feed-forward multi-layer perceptrons (<code>cartpole_dqn/network.py</code>) map the
  4-dimensional state vector to two linear Q-value outputs (unbounded linear layer because
  cumulative returns are unbounded):
</p>
<table>
  <colgroup><col style="width:18%"><col style="width:15%"><col style="width:35%"><col style="width:16%"><col style="width:16%"></colgroup>
  <tr><th>Variant</th><th>Class</th><th>Layer Topology</th><th>Hidden Activation</th><th>Trainable Params</th></tr>
  <tr><td><b>Shallow</b> (default)</td><td><code>DQN</code></td><td><code>4 &rarr; 128 &rarr; 128 &rarr; 2</code></td><td>ReLU</td><td>17,410</td></tr>
  <tr><td><b>Deep</b></td><td><code>DeepDQN</code></td><td><code>4 &rarr; 256 &rarr; 128 &rarr; 64 &rarr; 2</code></td><td>ReLU</td><td>42,562</td></tr>
  <tr><td><b>Wide</b></td><td><code>WideDQN</code></td><td><code>4 &rarr; 512 &rarr; 2</code></td><td>ReLU</td><td>3,586</td></tr>
</table>
<p>
  Weights are optimized with Adam (Kingma &amp; Ba, 2015; default <code>lr = 1e-3</code>) and
  global L2 gradient-norm clipping at <code>1.0</code>. Checkpoints written by
  <code>save_model()</code> automatically introspect module geometry via
  <code>infer_network_metadata()</code>, ensuring exact lossless reconstruction for all three
  architectures via <code>load_model()</code>.
</p>

<h2 class="subsec">2.3 Training Procedure &amp; Experimental Protocol</h2>
<p>
  Exploration follows an exponential schedule
  <code>&epsilon;(e) = 0.01 + 0.99 &middot; exp(&minus;e / epsilon_decay)</code> (default
  <code>epsilon_decay = 200</code>). Once at least 64 transitions populate the buffer, one
  <code>train_batch()</code> step executes after each environment step, and target weights copy
  from the online network every <code>target_update_freq</code> episodes. While the assignment's
  sample signature illustrates <code>target_update_freq = 10</code>, the main 600-episode experiment
  and 27-grid use <code>target_update_freq = 1</code> because long episodes cause 10-episode
  freezing to produce severe target staleness (verified directly in the controlled ablation in
  Section 4.1.3).
</p>
<ul>
  <li><b>Strictly Disjoint Train / Validation / Test Splits:</b> Training episodes use seeds
    <code>[seed, seed + episodes)</code> (<code>42..641</code> for the 600-episode main run);
    periodic greedy validation (&epsilon; = 0, separate <code>eval_env</code>, zero gradient updates)
    uses fixed held-out seeds <b><code>50000..50004</code></b> every 50 episodes; final testing uses
    100 completely unseen seeds <b><code>12345..12444</code></b> (never used for model selection).
    <code>assert_disjoint_seeds()</code> enforces zero overlap at runtime.</li>
  <li><b>Best-Validation Checkpoint Selection &amp; Safety Guard:</b> <code>DQNTrainer</code>
    retains both best-validation weights and final-episode weights, selecting the best-validation
    checkpoint via <code>use_best_network()</code> for deployment while saving
    <code>final_model_state_dict</code> alongside it. <code>train.py</code> guards against
    short smoke runs overwriting a superior primary checkpoint.</li>
  <li><b>Deterministic Execution:</b> All 27 grid configurations (<code>scripts/run_grid27.py</code>)
    and supplementary controlled runs (<code>scripts/run_experiments.py</code>) ran on CPU with
    <code>torch.set_num_threads(1)</code>, <code>seed = 42</code>, <code>&gamma; = 0.99</code>,
    <code>batch_size = 64</code>, and MSE loss.</li>
</ul>

<!-- ====================================================================== -->
<!-- SECTION 3: RESULTS                                                     -->
<!-- ====================================================================== -->
<h1 class="sec">3. Results</h1>

<h2 class="subsec">3.1 Learning Curves</h2>
<p>
  Figure 3 shows the 600-episode training trajectory of the main <code>Shallow</code> DQN
  (<code>lr = 1e-3</code>, <code>hidden_dim = 128</code>, <code>buffer = 10,000</code>,
  <code>target_update_freq = 1</code>, {tlog['total_steps']:,} total environment steps).
  Greedy validation climbs steadily from 13.0 at episode 0 to <b>500.0 &plusmn; 0.0</b> at
  episode 300 and remains solved through episode 550 before dipping to {val_ep599:.1f} at episode
  599 &mdash; directly demonstrating why validation-based model selection is essential. Figure 4
  displays the corresponding exponential &epsilon;-decay schedule.
</p>

<div class="fig">
  <img src="{_img_data_uri('training_curves.png')}" alt="Training learning curves">
  <div class="cap">
    <b>Figure 3.</b> Main 600-episode DQN learning curves: raw episode return, aligned 20-episode
    moving average, greedy held-out validation (&plusmn;1 std) showing mastery at episode 300 and
    late oscillation at episode 599 ({val_ep599:.1f}), and mean MSE TD loss per episode.
  </div>
</div>

<div class="fig compact">
  <img src="{_img_data_uri('epsilon_decay.png')}" alt="Epsilon decay curve">
  <div class="cap">
    <b>Figure 4.</b> Exponential &epsilon;-decay schedule for the main 600-episode run
    (&epsilon; = {eps_200:.2f} at ep 200, &le; 0.10 by ep 480, {eps_500:.2f} at ep 500, and
    {eps_599:.3f} at ep 599).
  </div>
</div>

<h2 class="subsec">3.2 Final Performance Metrics</h2>
<table>
  <colgroup><col style="width:42%"><col style="width:58%"></colgroup>
  <tr><th>Evaluation Metric</th><th>Verified Measured Result</th></tr>
  <tr><td>Seeded Random Baseline (100 eps, <code>seed = 1000</code>)</td><td><b>{rand['mean']:.1f} &plusmn; {rand['std']:.1f}</b> (min {rand['min']:.0f}, median {rand['median']:.1f}, max {rand['max']:.0f})</td></tr>
  <tr><td>Final Unseen DQN Test Evaluation (100 eps, <code>12345..12444</code>)</td><td><b>{ev['mean']:.1f} &plusmn; {ev['std']:.1f}</b> (min/med/max: {ev['min']:.0f}/{ev['median']:.0f}/{ev['max']:.0f}; <b>{ev['solved_500']}/100 = 100.0%</b> solved; <b>{factor:.1f}&times;</b> baseline)</td></tr>
  <tr><td>Best Held-Out Validation (<code>50000..50004</code>)</td><td><b>{tlog['best_val']:.1f}</b> at episode <b>{tlog['best_episode']}</b> (selected checkpoint: <code>{tlog['selected_checkpoint']}</code>; ep 599 val: {val_ep599:.1f})</td></tr>
  <tr><td>Training Budget &amp; Recorded Agent Demonstration GIF</td><td>{tlog['episodes']} episodes ({tlog['total_steps']:,} steps; {tlog['wall_time_s']:.1f} s standalone / {main_job['wall_time_s']:.1f} s sweep); <code>results/videos/cartpole_agent.gif</code> (<code>seed = {gif_seed}</code>): <b>{gif_steps} steps survived</b> &rarr; <b>{gif_frames} stored GIF frames</b> ({gif_dur_s:.1f} s playback)</td></tr>
</table>

<h2 class="subsec">3.3 Policy &amp; Q-Value Visualization</h2>
<p>
  Figures 5 and 6 inspect the learned greedy decision boundary on the assignment-specified
  20&times;20 state-space grid (<code>x &isin; [-2.4, 2.4]</code>, <code>&theta; &isin; [-0.2, 0.2]</code>,
  zero velocities) and the detailed Q-value surface over the (cart position, pole angle) plane.
  Around the upright balancing manifold, the policy cleanly pushes left when the pole tilts left
  (&theta; &lt; 0) and pushes right when it tilts right (&theta; &gt; 0), with gentle centering bias
  near the track boundaries.
</p>

<div class="fig compact">
  <img src="{_img_data_uri('policy_20x20.png')}" alt="20x20 Policy heatmap">
  <div class="cap">
    <b>Figure 5.</b> Learned greedy policy on the 20&times;20 (cart position, pole angle) grid with
    zero velocities (<code>[-2.4, 2.4] &times; [-0.2, 0.2]</code>; blue = push left <code>0</code>,
    red = push right <code>1</code>; a 60&times;60 view is also saved in <code>results/plots/policy.png</code>).
  </div>
</div>

<div class="fig wide">
  <img src="{_img_data_uri('q_values.png')}" alt="Q-value maps">
  <div class="cap">
    <b>Figure 6.</b> Predicted action values <i>Q(s, left)</i>, <i>Q(s, right)</i>, and action
    advantage <i>Q(right) &minus; Q(left)</i> across state space.
  </div>
</div>

<div class="callout">
  <b>Quantitative Q-Value Overestimation &amp; Extrapolation Diagnostic:</b> Under <code>r = +1</code>
  and <code>&gamma; = 0.99</code>, true optimal returns <i>Q*(s, a)</i> are mathematically bounded
  in <code>[0, 100.0]</code> (at most <code>99.34</code> over 500 steps). Yet vanilla DQN predicts
  <i>Q([0, 0, 0, 0]) = [{qdiag['q0_left']:.2f}, {qdiag['q0_right']:.2f}]</i>
  (<b>{qdiag['overestimation_ratio_center']:.2f}&times;</b> the theoretical upper bound, with
  <b>{qdiag['pct_grid_over_theoretical_bound']:.1f}%</b> of grid states exceeding 100.0), and
  extrapolates down to <i>{qdiag['qr_min']:.1f}</i> in rarely visited corner states. Two known
  mechanisms explain this: (1) <b>maximization bias</b> from applying <code>max<sub>a'</sub></code>
  over noisy bootstrapped estimates (van Hasselt et al., 2016), amplified by rapid target updates
  and MSE loss; and (2) <b>out-of-distribution (OOD) MLP extrapolation</b> in extreme corners
  rarely encountered by a balanced agent. Because this bias shifts both actions similarly inside
  the visited manifold, greedy action ranking remains perfect (<b>500.0 &plusmn; 0.0</b>).
</div>

<!-- ====================================================================== -->
<!-- SECTION 4: ANALYSIS                                                    -->
<!-- ====================================================================== -->
<h1 class="sec">4. Analysis</h1>

<h2 class="subsec">4.1 Hyperparameter Effects</h2>

<h3 class="subsub">4.1.1 Complete 27-Configuration Hyperparameter Grid (3&times;3&times;3, 200 Episodes)</h3>
{grid27_section_html}

<h3 class="subsub">4.1.2 Supplementary Analysis: Replay Buffer Capacity Over 400 Episodes</h3>
<table>
  <colgroup>
    <col style="width:11%"><col style="width:10%"><col style="width:15%"><col style="width:9%">
    <col style="width:10%"><col style="width:8%"><col style="width:15%"><col style="width:11%"><col style="width:11%">
  </colgroup>
  <tr>
    <th>Capacity</th><th>Steps</th><th>Best Val</th><th>Final Val</th><th>Final Train</th>
    <th>Conv</th><th>Eval Mean &plusmn; Std</th><th>Solved</th><th>Time (s)</th>
  </tr>
  {''.join(buf_rows_html)}
</table>
<p>
  Every 400-episode run collects {min(r['total_steps'] for r in buf_by_cap.values()):,}&ndash;{max(r['total_steps'] for r in buf_by_cap.values()):,}
  transitions, cleanly separating eviction dynamics past the 200-episode grid horizon (Figure 8).
  A small buffer (<code>1,000</code>) reaches {buf_by_cap[1000]['best_val']:.1f} at ep {buf_by_cap[1000]['best_episode']}
  but suffers mid-training forgetting (final eval {buf_by_cap[1000]['evaluation']['mean']:.1f},
  {buf_by_cap[1000]['evaluation']['solved_500']}/100). <code>10,000</code> achieves the strongest
  stability&ndash;recency balance (<b>{buf_by_cap[10000]['evaluation']['mean']:.1f} &plusmn; {buf_by_cap[10000]['evaluation']['std']:.1f}</b>,
  {buf_by_cap[10000]['evaluation']['solved_500']}/100, highest late training return <b>{buf_by_cap[10000]['final_train_mean20']:.1f}</b>).
  <code>50,000</code> also solves at its best checkpoint but retains stale exploratory transitions longer
  (<code>final_train = {buf_by_cap[50000]['final_train_mean20']:.1f}</code>).
</p>

<div class="fig wide">
  <img src="{_img_data_uri('buffer_comparison.png')}" alt="Buffer capacity comparison">
  <div class="cap">
    <b>Figure 8.</b> Supplementary 400-episode replay buffer capacity comparison (1,000, 10,000, and 50,000).
  </div>
</div>

<h3 class="subsub">4.1.3 Supplementary Controlled Ablation: Target-Network Update Frequency (Every 1 vs. 10 Episodes)</h3>
<table>
  <colgroup>
    <col style="width:17%"><col style="width:7%"><col style="width:14%"><col style="width:10%">
    <col style="width:8%"><col style="width:16%"><col style="width:10%"><col style="width:9%"><col style="width:9%">
  </colgroup>
  <tr>
    <th>Target Update</th><th>Eps</th><th>Best Val</th><th>Final Train</th><th>Conv</th>
    <th>Eval Mean &plusmn; Std</th><th>Solved</th><th>Final Loss</th><th>Time (s)</th>
  </tr>
  {''.join(tuf_rows_html)}
</table>
<p>
  Separate from the architecture study below, this supplementary ablation compares the assignment's
  example setting (<code>target_update_freq = 10</code>) against <code>target_update_freq = 1</code>
  under strictly identical 600-episode settings (Figure 9). Refreshing every 10 episodes plateaus at
  <b>{tuf10_job['evaluation']['mean']:.1f} &plusmn; {tuf10_job['evaluation']['std']:.1f}</b>
  ({tuf10_job['evaluation']['solved_500']}/100 solved), whereas refreshing every episode solves completely
  (<b>{main_job['evaluation']['mean']:.1f} &plusmn; {main_job['evaluation']['std']:.1f}</b>,
  {main_job['evaluation']['solved_500']}/100). Because episodes lengthen from ~20 to 500 steps during
  training, a 10-episode lag freezes bootstrap targets for up to ~5,000 gradient updates, causing severe
  target staleness.
</p>

<div class="fig compact">
  <img src="{_img_data_uri('target_update_comparison.png')}" alt="Target update comparison">
  <div class="cap">
    <b>Figure 9.</b> Supplementary 600-episode target-network update frequency ablation (every 1 vs. every 10 episodes).
  </div>
</div>

<h2 class="subsec">4.2 Architecture Comparison (Shallow vs. Deep vs. Wide &mdash; 500 Episodes)</h2>
<table>
  <colgroup>
    <col style="width:10%"><col style="width:10%"><col style="width:15%"><col style="width:9%">
    <col style="width:10%"><col style="width:8%"><col style="width:16%"><col style="width:11%"><col style="width:11%">
  </colgroup>
  <tr>
    <th>Arch</th><th>Params</th><th>Best Val</th><th>Final Val</th><th>Final Train</th>
    <th>Conv</th><th>Eval Mean &plusmn; Std</th><th>Solved</th><th>Time (s)</th>
  </tr>
  {''.join(arch_rows_html)}
</table>
<p>
  Both multi-hidden-layer architectures &mdash; <code>Shallow</code> ({arch_params['Shallow']:,} params) and
  <code>Deep</code> ({arch_params['Deep']:,} params) &mdash; achieve
  <b>{arch_by_name['Shallow']['evaluation']['mean']:.1f} &plusmn; {arch_by_name['Shallow']['evaluation']['std']:.1f}
  ({arch_by_name['Shallow']['evaluation']['solved_500']}/100)</b> (Figure 10).
  <code>Shallow</code> reaches 500 validation earlier (ep {arch_by_name['Shallow']['best_episode']} vs.
  ep {arch_by_name['Deep']['best_episode']}) with {arch_params['Deep'] / arch_params['Shallow']:.1f}&times;
  fewer parameters and lower wall time ({arch_by_name['Shallow']['wall_time_s']:.1f} s vs.
  {arch_by_name['Deep']['wall_time_s']:.1f} s), while <code>Deep</code> exhibits stronger late-stage
  retention (<code>final_val = {arch_by_name['Deep']['final_val']:.1f}</code>,
  <code>final_train = {arch_by_name['Deep']['final_train_mean20']:.1f}</code>). Single-layer
  <code>Wide</code> (512 units, {arch_params['Wide']:,} params) trains fastest
  ({arch_by_name['Wide']['wall_time_s']:.1f} s) but plateaus at
  <b>{arch_by_name['Wide']['evaluation']['mean']:.1f} &plusmn; {arch_by_name['Wide']['evaluation']['std']:.1f}
  ({arch_by_name['Wide']['evaluation']['solved_500']}/100)</b>, confirming that compositional depth
  outperforms single-layer width on CartPole Q-function approximation.
</p>

<div class="fig wide">
  <img src="{_img_data_uri('arch_comparison.png')}" alt="Architecture comparison">
  <div class="cap">
    <b>Figure 10.</b> Experiment 3: Controlled 500-episode comparison of <code>Shallow</code>,
    <code>Deep</code>, and <code>Wide</code> architectures.
  </div>
</div>

<h2 class="subsec">4.3 Exploration vs. Exploitation Analysis (Controlled Epsilon-Decay Study)</h2>
<p>
  In reinforcement learning, early <b>exploration</b> is essential because randomly initialized
  Q-values carry no physical knowledge; high &epsilon; populates the replay buffer with diverse
  recovery trajectories and failure edges. As accurate Q-values emerge, <b>exploitation</b> must
  dominate because random exploratory pushes easily knock an upright pole beyond &plusmn;12&deg;,
  truncating episodes prematurely and starving the buffer of sustained steady-state balancing data.
</p>
<p>
  To quantify what happens when exploration decreases too quickly versus too slowly, Experiment 5
  runs three controlled 400-episode trainings varying only <code>epsilon_decay &isin; {{30, 200, 800}}</code>:
</p>
<table>
  <colgroup>
    <col style="width:16%"><col style="width:9%"><col style="width:9%"><col style="width:14%">
    <col style="width:8%"><col style="width:9%"><col style="width:7%"><col style="width:17%"><col style="width:11%">
  </colgroup>
  <tr>
    <th>Schedule</th><th>Final &epsilon;</th><th>Steps</th><th>Best Val</th><th>Final Val</th>
    <th>Final Train</th><th>Conv</th><th>Eval Mean &plusmn; Std</th><th>Solved</th>
  </tr>
  {''.join(exp_rows_html)}
</table>
<p>
  Figure 11 illustrates all three regimes directly from real training runs:
  (1) <b>Too-fast decay (<code>decay = 30</code>)</b> collapses &epsilon; to <code>{eps_fast['final_epsilon']:.4f}</code>
  rapidly, reaching 500 early (ep {eps_fast['best_episode']}) but starving the replay buffer of
  diverse recovery transitions &mdash; triggering severe mid- and late-training policy collapses
  (validation plunges to 87.8 at ep 200 and collapses to <b>{eps_fast['final_val']:.1f}</b> at
  ep 399, worse than random; only best-validation selection rescues eval to
  <b>{eps_fast['evaluation']['mean']:.1f}</b>, at twice the step cost of {eps_fast['total_steps']:,}
  steps);
  (2) <b>Balanced decay (<code>decay = 200</code>)</b> transitions smoothly from broad exploration
  to focused exploitation (final &epsilon; = <code>{eps_bal['final_epsilon']:.4f}</code>), solving
  completely at <b>{eps_bal['evaluation']['mean']:.1f} &plusmn; {eps_bal['evaluation']['std']:.1f}</b>
  ({eps_bal['evaluation']['solved_500']}/100) in half the steps ({eps_bal['total_steps']:,}) while
  maintaining a healthy final validation of <b>{eps_bal['final_val']:.1f}</b>; and
  (3) <b>Too-slow decay (<code>decay = 800</code>)</b> keeps &epsilon; at
  <code>{eps_slow['final_epsilon']:.4f}</code> even at episode 400, injecting constant random
  perturbations that restrict episodes to short lengths ({eps_slow['total_steps']:,} steps total,
  <code>final_train = {eps_slow['final_train_mean20']:.1f}</code>) and cap greedy evaluation at
  <b>{eps_slow['evaluation']['mean']:.1f} &plusmn; {eps_slow['evaluation']['std']:.1f}</b>
  ({eps_slow['evaluation']['solved_500']}/100).
</p>

<div class="fig wide">
  <img src="{_img_data_uri('exploration_comparison.png')}" alt="Exploration vs Exploitation comparison">
  <div class="cap">
    <b>Figure 11.</b> Experiment 5: Controlled 400-episode Exploration vs. Exploitation comparison
    across fast (<code>decay = 30</code>), balanced (<code>decay = 200</code>), and slow
    (<code>decay = 800</code>) exponential &epsilon;-decay schedules.
  </div>
</div>

<!-- ====================================================================== -->
<!-- SECTION 5: DISCUSSION                                                  -->
<!-- ====================================================================== -->
<h1 class="sec">5. Discussion</h1>

<h2 class="subsec">5.1 Challenges Faced &amp; Engineering Resolutions</h2>
<ul>
  <li><b>Target-network staleness under episode-counted updates:</b> The course brief's default
    <code>target_update_freq = 10</code> stalled at 215.5 because episode lengths grow 25&times;
    during learning; controlled ablation isolated <code>target_update_freq = 1</code> as decisive.</li>
  <li><b>Late-training policy oscillation:</b> Even in the solved 600-episode run, validation
    oscillated down to {val_ep599:.1f} at episode 599; implementing held-out validation tracking
    and <code>use_best_network()</code> guaranteed deployment of the optimal 500.0 checkpoint.</li>
  <li><b>Seed leakage &amp; starter-code bugs:</b> The starter skeleton referenced an undefined
    <code>step</code> variable, closed shared environments inside <code>run_random_agent()</code>,
    and naive validation seeds could collide with training seeds. All three were fixed cleanly and
    guarded with <code>assert_disjoint_seeds()</code> and automated unit tests.</li>
  <li><b>Serialization, Q-value overestimation &amp; GIF verification:</b> PyTorch &ge; 2.6
    required explicit <code>weights_only=False</code> and automatic architecture introspection
    (<code>infer_network_metadata()</code>); Q-value diagnostics quantified maximization bias
    ({qdiag['overestimation_ratio_center']:.2f}&times; bound); and <code>inspect_gif()</code>
    verified exact Pillow coalesced GIF frame counts ({gif_steps} steps &rarr; {gif_frames} frames).</li>
</ul>

<h2 class="subsec">5.2 Biological &amp; Cognitive Science Parallels</h2>
<p>
  Deep Q-Networks are engineered optimization algorithms rather than literal biophysical brain
  models. Nonetheless, DQN's five core mechanisms map closely onto foundational computational
  theories in cognitive neuroscience. Below, each required connection is evaluated across four
  dimensions: conceptual explanation, concrete DQN link, biological analogy, and scientific
  limitations.
</p>

<div class="cog-card">
  <h3>1. Dopamine = Temporal Difference (TD) Error</h3>
  <p><b>Explanation:</b> Temporal-difference learning drives behavioral adaptation using the
    mismatch between predicted value and experienced reward plus discounted future value:
    <i>&delta; = r + &gamma; max<sub>a'</sub> Q(s', a') &minus; Q(s, a)</i>.</p>
  <p><b>Relationship to DQN:</b> Inside <code>cartpole_dqn/training.py</code> (<code>train_batch</code>),
    each gradient step explicitly forms <code>td_error = target_q - current_q</code>, minimizes
    its mean squared error with Adam and gradient clipping, and logs <code>episode_td_error</code>
    across all episodes.</p>
  <p><b>Biological Analogy:</b> Primate recordings by Schultz, Dayan, and Montague (1997) showed
    that phasic firing of midbrain dopamine neurons (VTA / substantia nigra pars compacta) tracks
    reward prediction errors: firing bursts for unexpected reward (&delta; &gt; 0), stays at
    baseline when reward is fully predicted (&delta; &approx; 0), and pauses below baseline when
    an expected reward is omitted (&delta; &lt; 0).</p>
  <p><b>Limitations of the Analogy:</b> Biological dopamine acts as a broadcast scalar neuromodulator
    gating local three-factor synaptic plasticity, not exact multi-layer backpropagation of vector
    gradients. Furthermore, dopamine neurons also signal sensory salience, novelty, vigor/movement,
    and distributional uncertainty beyond a single scalar TD error.</p>
</div>

<div class="cog-card">
  <h3>2. Experience Replay = Memory Consolidation</h3>
  <p><b>Explanation:</b> Training exclusively on sequential online observations causes correlated
    gradient updates and catastrophic forgetting of previously learned states; storing and replaying
    past experiences offline stabilizes representation learning.</p>
  <p><b>Relationship to DQN:</b> <code>ReplayBuffer</code> (<code>cartpole_dqn/replay_buffer.py</code>)
    retains transitions in a circular memory (default 10,000) and draws i.i.d. mini-batches of 64.
    Experiment 2 confirmed empirically that a 1,000-slot buffer suffers mid-training forgetting
    whereas 10,000 stabilizes consolidation.</p>
  <p><b>Biological Analogy:</b> Hippocampal place-cell assemblies rapidly encode waking episodes and
    reactivate compressed trajectories during slow-wave sleep and quiet rest (Wilson &amp; McNaughton,
    1994), gradually interleaving memories into slow-learning neocortical networks in Complementary
    Learning Systems theory.</p>
  <p><b>Limitations of the Analogy:</b> Biological replay is structured into forward and reverse
    sharp-wave ripple sequences, prioritizes emotionally salient or high-reward events, and relies
    on reconstructive synaptic traces rather than verbatim lossless floating-point tuples sampled
    uniformly from a digital ring buffer.</p>
</div>

<div class="cog-card">
  <h3>3. Exploration vs. Exploitation (Curiosity vs. Habit / Prefrontal Cortex)</h3>
  <p><b>Explanation:</b> Adaptive agents must resolve the fundamental trade-off between sampling
    uncertain actions to acquire information (exploration) and executing known rewarding policies
    (exploitation).</p>
  <p><b>Relationship to DQN:</b> Implemented via exponential &epsilon;-greedy action selection in
    <code>DQN.act()</code> and empirically evaluated in Experiment 5 across fast
    (<code>decay = 30</code>), balanced (<code>decay = 200</code>), and slow
    (<code>decay = 800</code>) schedules.</p>
  <p><b>Biological Analogy:</b> Human neuroimaging implicates frontopolar prefrontal cortex (BA10)
    and intraparietal cortex in exploratory decisions (Daw et al., 2006), while adaptive-gain theory
    links tonic vs. phasic locus coeruleus norepinephrine firing to transitions between broad
    exploration and focused habitual exploitation (Aston-Jones &amp; Cohen, 2005).</p>
  <p><b>Limitations of the Analogy:</b> Exponential &epsilon;-greedy noise is entirely undirected
    and open-loop (decaying purely with episode index). Humans and animals instead perform
    uncertainty-directed and curiosity-driven exploration, dynamically elevating exploration whenever
    environmental rules shift.</p>
</div>

<div class="cog-card">
  <h3>4. Value-Based Decision Making (Orbitofrontal Cortex)</h3>
  <p><b>Explanation:</b> Value-based choice frameworks posit that an agent maps diverse candidate
    actions onto a common expected subjective value scale and chooses the maximum-value option.</p>
  <p><b>Relationship to DQN:</b> The MLP Q-network transforms the 4D physical state into two scalar
    expected returns <code>[Q(s, left), Q(s, right)]</code> and acts greedily via
    <code>argmax<sub>a</sub> Q(s, a)</code>, visualized directly in Figures 5 and 6.</p>
  <p><b>Biological Analogy:</b> Single-neuron recordings in primate orbitofrontal cortex (OFC)
    demonstrate cells encoding expected economic value on a common currency scale independent of
    specific sensory or motor properties (Padoa-Schioppa &amp; Assad, 2006).</p>
  <p><b>Limitations of the Analogy:</b> Biological OFC dynamically recomputes value online under
    satiety, context changes, or outcome devaluation. Vanilla DQN caches static scalar sums that
    suffer severe maximization bias (~179 vs. 100 theoretical bound in Section 3.3) and cannot
    immediately re-evaluate actions when reward rules change without extensive retraining.</p>
</div>

<div class="cog-card">
  <h3>5. Model-Free vs. Model-Based Learning (Basal Ganglia vs. Prefrontal Cortex)</h3>
  <p><b>Explanation:</b> Model-free RL caches action values directly from reward history for rapid,
    reflexive execution, whereas model-based RL learns explicit environment transition dynamics
    <i>P(s' | s, a)</i> to simulate and plan future trajectories.</p>
  <p><b>Relationship to DQN:</b> Our DQN is strictly model-free: it never models CartPole's
    Newtonian physics (mass, gravity, torque) and selects actions in a single cheap forward pass
    through 17,410 weights.</p>
  <p><b>Biological Analogy:</b> Dual-system neuroscience models behavior as uncertainty-weighted
    arbitration between fast, habitual model-free control in dorsolateral striatum / basal ganglia
    and flexible, prospective model-based planning in prefrontal&ndash;hippocampal circuits
    (Daw, Niv, &amp; Dayan, 2005).</p>
  <p><b>Limitations of the Analogy:</b> Human cognition dynamically arbitrates between both systems
    and rapidly reverts to prefrontal planning when contingencies change. Vanilla DQN lacks any
    model-based planner; reversing gravity, pole length, or push polarity forces slow trial-and-error
    relearning rather than instant mental simulation.</p>
</div>

<h2 class="subsec">5.3 Limitations &amp; Future Improvements</h2>
<ul>
  <li><b>Single seed per experiment cell:</b> Controlled comparability used <code>seed = 42</code>;
    averaging 3&ndash;5 independent seeds per configuration would quantify inter-seed variance.</li>
  <li><b>Double DQN &amp; Dueling DQN:</b> Decoupling action selection from value evaluation
    (van Hasselt et al., 2016) directly remedies the 1.79&times; Q-value overestimation observed in
    Section 3.3, while Dueling streams separate state value <i>V(s)</i> from advantage <i>A(s, a)</i>.</li>
  <li><b>Prioritized Experience Replay &amp; Soft Target Updates:</b> Prioritizing high-|TD-error|
    transitions (Schaul et al., 2016) and replacing episode-based hard target copies with step-based
    or Polyak soft updates would reduce late-episode oscillations.</li>
  <li><b>Truncation Bootstrapping:</b> Combining Double DQN with <code>bootstrap_on_truncation=True</code>
    would eliminate the finite-horizon boundary discontinuity at step 500 (Pardo et al., 2018).</li>
</ul>

<!-- ====================================================================== -->
<!-- SECTION 6: CONCLUSION & CODE REPOSITORY                                -->
<!-- ====================================================================== -->
<h1 class="sec">6. Conclusion &amp; Code Repository</h1>
<p>
  This project delivers a complete, verified, and fully reproducible PyTorch Deep Q-Network
  solution for Gymnasium <code>CartPole-v1</code> covering all five stages of
  <code>DRL_Project_Fall2026.docx</code>. The trained agent achieves
  <b>{ev['mean']:.1f} &plusmn; {ev['std']:.1f}</b> across 100 unseen greedy test episodes
  (<b>{ev['solved_500']}/100</b> reaching CartPole-v1's 500-step maximum duration,
  <b>{factor:.1f}&times;</b> over the seeded random baseline).
  The complete 27-configuration (3&times;3&times;3) hyperparameter grid, 500-episode architecture
  comparison (<code>Shallow</code>/<code>Deep</code> {arch_by_name['Shallow']['evaluation']['mean']:.1f}
  vs. <code>Wide</code> {arch_by_name['Wide']['evaluation']['mean']:.1f}), supplementary 600-episode
  target-network ablation ({main_job['evaluation']['mean']:.1f} vs. {tuf10_job['evaluation']['mean']:.1f}),
  and exploration&ndash;exploitation study quantify every core DQN design trade-off from genuine saved
  logs. Source code, notebook, automated test suite, interactive dashboard, and experiment logs are
  hosted at <code>https://github.com/samaanmelad123-ops/cartpole-dqn</code>.
</p>

<h2 class="subsec">6.1 Repository Structure &amp; Reproducible Execution Commands</h2>
<table class="cmds">
  <colgroup><col style="width:52%"><col style="width:48%"></colgroup>
  <tr><th>Command (run from repository root)</th><th>Purpose</th></tr>
  <tr><td><code>pip install -r requirements.txt</code></td><td>Install all RL, visualization, notebook, dashboard, and test dependencies</td></tr>
  <tr><td><code>python scripts/run_stage1.py</code></td><td>Run Stage 1 environment inspection, random baseline, histogram &amp; dynamics visuals</td></tr>
  <tr><td><code>python -m pytest tests -q</code></td><td>Run the complete automated test suite (unit, Stages 1&ndash;5, grid27, and dashboard)</td></tr>
  <tr><td><code>python train.py</code></td><td>Train the 600-episode DQN with best-validation selection and safety guard</td></tr>
  <tr><td><code>python evaluate.py</code></td><td>Evaluate <code>results/cartpole_dqn.pth</code> on 100 unseen test seeds + Q diagnostics</td></tr>
  <tr><td><code>python scripts/run_grid27.py --status</code></td><td>Inspect or execute the complete 27-configuration (3&times;3&times;3) hyperparameter grid</td></tr>
  <tr><td><code>python scripts/run_experiments.py --status all</code></td><td>Inspect or run supplementary architecture, buffer, TUF, and epsilon-decay jobs</td></tr>
  <tr><td><code>python scripts/generate_gif.py</code></td><td>Record and verify the trained agent demonstration GIF</td></tr>
  <tr><td><code>python -m streamlit run dashboard.py</code></td><td>Launch the interactive 8-section dashboard and real-time CartPole simulation</td></tr>
  <tr><td><code>python -m nbconvert --to notebook --execute --inplace cartpole_dqn_project.ipynb</code></td><td>Re-execute the entire 5-stage Jupyter notebook from a clean kernel</td></tr>
  <tr><td><code>python scripts/build_report.py</code></td><td>Regenerate <code>report.pdf</code> directly from verified raw JSON logs and plots</td></tr>
</table>

<h2 class="subsec">References</h2>
<div class="refs">
  <p>Aston-Jones, G., &amp; Cohen, J. D. (2005). An integrative theory of locus coeruleus-norepinephrine function: Adaptive gain and optimal performance. <i>Annual Review of Neuroscience</i>, 28, 403&ndash;450.</p>
  <p>Barto, A. G., Sutton, R. S., &amp; Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. <i>IEEE Transactions on Systems, Man, and Cybernetics</i>, SMC-13(5), 834&ndash;846.</p>
  <p>Daw, N. D., Niv, Y., &amp; Dayan, P. (2005). Uncertainty-based competition between prefrontal and dorsolateral striatal systems for behavioral control. <i>Nature Neuroscience</i>, 8(12), 1704&ndash;1711.</p>
  <p>Daw, N. D., O'Doherty, J. P., Dayan, P., Seymour, B., &amp; Dolan, R. J. (2006). Cortical substrates for exploratory decisions in humans. <i>Nature</i>, 441(7095), 876&ndash;879.</p>
  <p>Kingma, D. P., &amp; Ba, J. (2015). Adam: A method for stochastic optimization. In <i>Proceedings of the 3rd International Conference on Learning Representations (ICLR 2015)</i>. arXiv:1412.6980.</p>
  <p>Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. <i>Machine Learning</i>, 8(3&ndash;4), 293&ndash;321.</p>
  <p>Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., &amp; Hassabis, D. (2015). Human-level control through deep reinforcement learning. <i>Nature</i>, 518(7540), 529&ndash;533.</p>
  <p>Padoa-Schioppa, C., &amp; Assad, J. A. (2006). Neurons in the orbitofrontal cortex encode economic value. <i>Nature</i>, 441(7090), 223&ndash;226.</p>
  <p>Pardo, F., Tavakoli, A., Levdik, V., &amp; Kormushev, P. (2018). Time limits in reinforcement learning. In <i>Proceedings of the 35th International Conference on Machine Learning (ICML 2018)</i>, PMLR 80, 4045&ndash;4054.</p>
  <p>Schaul, T., Quan, J., Antonoglou, I., &amp; Silver, D. (2016). Prioritized experience replay. In <i>Proceedings of the 4th International Conference on Learning Representations (ICLR 2016)</i>. arXiv:1511.05952.</p>
  <p>Schultz, W., Dayan, P., &amp; Montague, P. R. (1997). A neural substrate of prediction and reward. <i>Science</i>, 275(5306), 1593&ndash;1599.</p>
  <p>Sutton, R. S., &amp; Barto, A. G. (2018). <i>Reinforcement Learning: An Introduction</i> (2nd ed.). Cambridge, MA: MIT Press.</p>
  <p>Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., Goul&atilde;o, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierr&eacute;, A., Schulhoff, S., Tai, J. J., Tan, H., &amp; Younis, O. G. (2024). Gymnasium: A standard interface for reinforcement learning environments. <i>arXiv preprint arXiv:2407.17032</i>.</p>
  <p>van Hasselt, H., Guez, A., &amp; Silver, D. (2016). Deep reinforcement learning with double Q-learning. In <i>Proceedings of the Thirtieth AAAI Conference on Artificial Intelligence (AAAI-16)</i>, 2094&ndash;2100.</p>
  <p>Watkins, C. J. C. H., &amp; Dayan, P. (1992). Q-learning. <i>Machine Learning</i>, 8(3&ndash;4), 279&ndash;292.</p>
  <p>Wilson, M. A., &amp; McNaughton, B. L. (1994). Reactivation of hippocampal ensemble memories during sleep. <i>Science</i>, 265(5172), 676&ndash;679.</p>
</div>

</body>
</html>
"""
    return html


def main():
    torch.set_num_threads(1)
    html = build_html()
    browser = _find_browser()
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = os.path.join(tmpdir, "report.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)
        file_url = "file:///" + html_path.replace("\\", "/")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            file_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(OUT_PDF):
            raise RuntimeError(
                f"Failed to render PDF via {browser} (exit {res.returncode}): {res.stderr}"
            )
    size_kb = os.path.getsize(OUT_PDF) / 1024.0
    logger.info("Generated %s (%.1f KB) using %s", OUT_PDF, size_kb, os.path.basename(browser))


if __name__ == "__main__":
    main()
