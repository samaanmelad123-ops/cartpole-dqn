"""Modular dark-theme UI design system and live HUD components for the DQN dashboard."""

import html
import inspect

import numpy as np
import streamlit as st
import torch

from .simulation import encode_frame_jpeg_b64

DARK_COLORS = {
    "bg": "#0B0F19",
    "surface": "#111827",
    "surface_alt": "#161F31",
    "border": "rgba(148, 163, 184, 0.16)",
    "grid": "rgba(148, 163, 184, 0.12)",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "cyan": "#38BDF8",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "coral": "#F43F5E",
    "violet": "#A78BFA",
    "indigo": "#6366F1",
}

_PLOTLY_SUPPORTS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def render_plotly(fig, key=None):
    """Render a full-width Plotly chart across Streamlit versions supporting width vs use_container_width."""
    if _PLOTLY_SUPPORTS_WIDTH:
        return st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": True, "displaylogo": False})
    return st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": True, "displaylogo": False})


def style_plotly(
    fig,
    title=None,
    height=360,
    xaxis_title=None,
    yaxis_title=None,
    show_legend=True,
    margin=None,
):
    m = margin or dict(l=18, r=18, t=44 if title else 22, b=18)
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.72)",
        plot_bgcolor="rgba(11, 15, 25, 0.65)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            color=DARK_COLORS["text"],
            size=12,
        ),
        height=height,
        margin=m,
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(11, 15, 25, 0.55)",
            bordercolor=DARK_COLORS["border"],
            borderwidth=1,
            font=dict(size=11, color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#334155",
            font=dict(family="JetBrains Mono, Consolas, monospace", size=12, color="#F8FAFC"),
        ),
    )
    if title:
        layout["title"] = dict(
            text=title,
            x=0.02,
            xanchor="left",
            font=dict(size=14, color="#F8FAFC"),
        )
    fig.update_layout(**layout)
    fig.update_xaxes(
        title_text=xaxis_title,
        gridcolor=DARK_COLORS["grid"],
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(color=DARK_COLORS["muted"], size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        gridcolor=DARK_COLORS["grid"],
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(color=DARK_COLORS["muted"], size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    return fig


def inject_dark_theme_css():
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

          html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #F1F5F9;
          }

          .stApp {
            background: radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.08) 0%, rgba(11, 15, 25, 0) 42%),
                        radial-gradient(circle at 88% 10%, rgba(16, 185, 129, 0.06) 0%, rgba(11, 15, 25, 0) 38%),
                        #0B0F19;
          }

          /* Tighten default Streamlit top chrome and whitespace */
          header[data-testid="stHeader"] {
            background: rgba(11, 15, 25, 0.72);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
          }
          .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 2.2rem !important;
            max-width: 1440px;
          }

          /* Sidebar styling */
          section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D1322 0%, #090D16 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
          }
          section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem !important;
          }

          /* Transform sidebar radio into sleek vertical navigation links */
          section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 4px;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 9px;
            padding: 8px 12px !important;
            margin: 0 !important;
            transition: all 0.15s ease;
            cursor: pointer;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(148, 163, 184, 0.08);
            border-color: rgba(148, 163, 184, 0.14);
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
          section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.16) 0%, rgba(56, 189, 248, 0.04) 100%);
            border-color: rgba(56, 189, 248, 0.38);
            box-shadow: inset 3px 0 0 #38BDF8;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 0.90rem !important;
            font-weight: 500 !important;
            color: #CBD5E1;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #F8FAFC !important;
            font-weight: 600 !important;
          }

          /* Custom Buttons */
          .stButton > button {
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            padding: 0.5rem 0.9rem !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            background: #151E30 !important;
            color: #E2E8F0 !important;
            transition: all 0.15s ease !important;
          }
          .stButton > button:hover {
            border-color: rgba(56, 189, 248, 0.55) !important;
            background: #1B273F !important;
            color: #FFFFFF !important;
          }
          .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 100%) !important;
            border: 1px solid rgba(56, 189, 248, 0.65) !important;
            color: #FFFFFF !important;
          }
          .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #0369A1 0%, #0284C7 100%) !important;
          }

          /* Tabs styling */
          .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: rgba(17, 24, 39, 0.7);
            padding: 5px;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.14);
          }
          .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            padding: 7px 14px;
            font-size: 0.85rem;
            font-weight: 500;
            color: #94A3B8;
          }
          .stTabs [aria-selected="true"] {
            background: rgba(56, 189, 248, 0.16) !important;
            color: #F8FAFC !important;
            font-weight: 600 !important;
          }
          .stTabs [data-baseweb="tab-highlight"] {
            display: none;
          }

          /* DataFrames & Tables */
          div[data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 11px;
            overflow: hidden;
          }

          /* Page header */
          .ai-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 16px;
            padding: 18px 22px;
            margin-bottom: 18px;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92) 0%, rgba(22, 31, 49, 0.84) 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
          }
          .ai-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.10em;
            color: #38BDF8;
            margin-bottom: 4px;
          }
          .ai-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            margin: 0 0 4px 0;
            line-height: 1.2;
          }
          .ai-subtitle {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0;
          }

          /* Badges & Status Pills */
          .ai-badge {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            white-space: nowrap;
            border: 1px solid transparent;
          }
          .badge-cyan { background: rgba(56, 189, 248, 0.14); color: #7DD3FC; border-color: rgba(56, 189, 248, 0.35); }
          .badge-emerald { background: rgba(16, 185, 129, 0.14); color: #6EE7B7; border-color: rgba(16, 185, 129, 0.35); }
          .badge-amber { background: rgba(245, 158, 11, 0.14); color: #FCD34D; border-color: rgba(245, 158, 11, 0.35); }
          .badge-coral { background: rgba(244, 63, 94, 0.14); color: #FDA4AF; border-color: rgba(244, 63, 94, 0.35); }
          .badge-slate { background: rgba(148, 163, 184, 0.14); color: #CBD5E1; border-color: rgba(148, 163, 184, 0.30); }

          .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
          }
          .dot-running { background: #10B981; box-shadow: 0 0 8px #10B981; animation: pulse 1.2s infinite; }
          .dot-paused  { background: #F59E0B; }
          .dot-idle    { background: #94A3B8; }
          .dot-done    { background: #38BDF8; }
          @keyframes pulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(0.85); }
          }

          /* KPI Grid Cards */
          .kpi-grid {
            display: grid;
            gap: 12px;
            margin-bottom: 16px;
          }
          .kpi-card {
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.88) 100%);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 12px;
            padding: 14px 16px;
            position: relative;
            overflow: hidden;
          }
          .kpi-card::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 2px;
            background: var(--accent, #38BDF8);
            opacity: 0.85;
          }
          .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 6px;
          }
          .kpi-value {
            font-family: 'JetBrains Mono', Consolas, monospace;
            font-size: 1.42rem;
            font-weight: 600;
            color: #F8FAFC;
            line-height: 1.15;
            margin-bottom: 4px;
          }
          .kpi-sub {
            font-size: 0.77rem;
            color: #94A3B8;
          }

          /* Callout / Info Banners */
          .ai-callout {
            background: rgba(17, 24, 39, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-left: 3px solid var(--accent, #38BDF8);
            border-radius: 10px;
            padding: 13px 16px;
            margin: 10px 0 14px 0;
          }
          .ai-callout-title {
            font-size: 0.86rem;
            font-weight: 600;
            color: #F8FAFC;
            margin-bottom: 4px;
          }
          .ai-callout-body {
            font-size: 0.84rem;
            color: #CBD5E1;
            line-height: 1.5;
            margin: 0;
          }

          /* Section subheader */
          .sec-heading {
            font-size: 1.02rem;
            font-weight: 600;
            color: #F8FAFC;
            letter-spacing: -0.01em;
            margin: 14px 0 10px 0;
            padding-bottom: 6px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
          }

          /* Sidebar Brand & Footer Card */
          .brand-box {
            padding: 10px 4px 14px 4px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            margin-bottom: 12px;
          }
          .brand-kicker {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38BDF8;
            margin-bottom: 4px;
          }
          .brand-name {
            font-size: 1.15rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            line-height: 1.2;
          }
          .brand-sub {
            font-size: 0.76rem;
            color: #94A3B8;
            margin-top: 3px;
          }
          .sidebar-meta {
            margin-top: 16px;
            padding: 12px;
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.14);
            font-size: 0.76rem;
            color: #94A3B8;
            line-height: 1.55;
          }
          .sidebar-meta strong { color: #E2E8F0; }

          /* Live Simulation Console Layout */
          .sim-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.38fr) minmax(0, 1fr);
            gap: 16px;
            align-items: start;
            margin-top: 10px;
          }
          @media (max-width: 980px) {
            .sim-grid { grid-template-columns: 1fr; }
          }
          .sim-panel {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            overflow: hidden;
          }
          .sim-panel-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 14px;
            background: #0F172A;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            font-size: 0.78rem;
            color: #94A3B8;
          }
          .sim-viewport-wrap {
            padding: 12px;
            background: #0B1120;
            display: flex;
            justify-content: center;
            align-items: center;
          }
          .sim-viewport-img {
            width: 100%;
            height: auto;
            display: block;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
          }
          .sim-strip {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 8px;
            padding: 10px 14px;
            background: #0F172A;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
          }
          .sim-mini-stat {
            background: rgba(17, 24, 39, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 8px;
            padding: 8px 10px;
          }
          .sim-mini-lbl {
            font-size: 0.67rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
          }
          .sim-mini-val {
            font-family: 'JetBrains Mono', Consolas, monospace;
            font-size: 1.02rem;
            font-weight: 600;
            color: #F8FAFC;
            margin-top: 2px;
          }
          .telemetry-body {
            padding: 14px;
          }
          .state-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 9px;
            margin-bottom: 12px;
          }
          .state-cell {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.13);
            border-radius: 9px;
            padding: 9px 11px;
          }
          .state-cell-lbl {
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
          }
          .state-cell-val {
            font-family: 'JetBrains Mono', Consolas, monospace;
            font-size: 1.05rem;
            font-weight: 600;
            color: #F8FAFC;
            margin-top: 3px;
          }
          .state-cell-sub {
            font-size: 0.72rem;
            color: #64748B;
            margin-top: 2px;
          }
          .meter-row {
            margin-bottom: 10px;
          }
          .meter-hdr {
            display: flex;
            justify-content: space-between;
            font-size: 0.74rem;
            color: #CBD5E1;
            margin-bottom: 4px;
          }
          .meter-track {
            height: 7px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.16);
            overflow: hidden;
          }
          .meter-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.08s linear;
          }
          .q-box {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 10px 12px;
            margin: 10px 0 12px 0;
          }
          .q-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 6px 8px;
            border-radius: 7px;
            font-family: 'JetBrains Mono', Consolas, monospace;
            font-size: 0.83rem;
            margin-top: 5px;
          }
          .q-active {
            background: rgba(56, 189, 248, 0.16);
            border: 1px solid rgba(56, 189, 248, 0.45);
            color: #F8FAFC;
            font-weight: 600;
          }
          .q-inactive {
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid transparent;
            color: #94A3B8;
          }

          /* Cognitive Science & Theory Cards */
          .theory-card {
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.90) 0%, rgba(15, 23, 42, 0.85) 100%);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-left: 3px solid #38BDF8;
            border-radius: 12px;
            padding: 15px 18px;
            margin-bottom: 12px;
          }
          .theory-card h4 {
            margin: 0 0 8px 0;
            font-size: 0.98rem;
            font-weight: 600;
            color: #F8FAFC;
          }
          .theory-card p {
            margin: 0 0 6px 0;
            font-size: 0.85rem;
            line-height: 1.55;
            color: #CBD5E1;
          }
          .theory-card strong { color: #7DD3FC; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow, title, subtitle, badge=None, badge_tone="cyan"):
    badge_html = ""
    if badge:
        badge_html = f'<span class="ai-badge badge-{badge_tone}">{html.escape(badge)}</span>'
    st.markdown(
        f"""
        <div class="ai-header">
          <div>
            <div class="ai-eyebrow">{html.escape(eyebrow)}</div>
            <div class="ai-title">{html.escape(title)}</div>
            <p class="ai-subtitle">{html.escape(subtitle)}</p>
          </div>
          {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards, columns=4):
    """Render a responsive grid of custom dark KPI cards.

    Each card dict supports: `label`, `value`, `sub` (optional), `accent` (hex).
    """
    items = []
    for card in cards:
        accent = card.get("accent", DARK_COLORS["cyan"])
        sub = card.get("sub", "")
        sub_html = f'<div class="kpi-sub">{html.escape(str(sub))}</div>' if sub else ""
        items.append(
            f'<div class="kpi-card" style="--accent:{accent};">'
            f'<div class="kpi-label">{html.escape(str(card["label"]))}</div>'
            f'<div class="kpi-value">{html.escape(str(card["value"]))}</div>'
            f"{sub_html}"
            f"</div>"
        )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns: repeat({int(columns)}, minmax(0, 1fr));">'
        f'{"".join(items)}</div>',
        unsafe_allow_html=True,
    )


def render_section_heading(text):
    st.markdown(f'<div class="sec-heading">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_info_banner(title, body, accent="#38BDF8"):
    st.markdown(
        f"""
        <div class="ai-callout" style="--accent:{accent};">
          <div class="ai-callout-title">{html.escape(title)}</div>
          <p class="ai-callout-body">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_live_trajectory_svg(trajectory, width=420, height=118):
    """Render an inline SVG waveform of the most recent 160 CartPole state steps."""
    pts = trajectory[-160:] if len(trajectory) > 160 else trajectory
    pad_l, pad_r, pad_t, pad_b = 34, 10, 14, 18
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    mid_y = pad_t + plot_h / 2.0

    def _polyline(values, vmax):
        n = len(values)
        if n == 0:
            return ""
        coords = []
        for idx, val in enumerate(values):
            x = pad_l + (plot_w * idx / max(1, n - 1))
            clamped = max(-vmax, min(vmax, float(val)))
            y = mid_y - (clamped / vmax) * (plot_h * 0.44)
            coords.append(f"{x:.1f},{y:.1f}")
        return " ".join(coords)

    xs = [p["cart_position"] for p in pts]
    ths = [p["pole_angle_deg"] for p in pts]
    x_line = _polyline(xs, 2.4)
    th_line = _polyline(ths, 12.0)

    step_start = pts[0]["step"] if pts else 0
    step_end = pts[-1]["step"] if pts else 0

    return f"""
    <div style="background:rgba(15,23,42,0.85);border:1px solid rgba(148,163,184,0.14);border-radius:10px;padding:8px 10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.70rem;color:#94A3B8;margin-bottom:4px;">
        <span style="text-transform:uppercase;letter-spacing:0.07em;font-weight:600;">Live State Trajectory (Steps {step_start}..{step_end})</span>
        <span>
          <span style="color:#38BDF8;font-weight:600;">&#9644; Cart x</span>
          &nbsp;
          <span style="color:#F43F5E;font-weight:600;">&#9644; Angle &theta;</span>
        </span>
      </div>
      <svg viewBox="0 0 {width} {height}" style="width:100%;height:auto;display:block;">
        <line x1="{pad_l}" y1="{pad_t}" x2="{width - pad_r}" y2="{pad_t}" stroke="rgba(244,63,94,0.35)" stroke-dasharray="3,3" stroke-width="1"/>
        <line x1="{pad_l}" y1="{mid_y:.1f}" x2="{width - pad_r}" y2="{mid_y:.1f}" stroke="rgba(148,163,184,0.22)" stroke-width="1"/>
        <line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="rgba(244,63,94,0.35)" stroke-dasharray="3,3" stroke-width="1"/>
        <text x="4" y="{pad_t + 4}" fill="#64748B" font-size="9" font-family="JetBrains Mono,monospace">+lim</text>
        <text x="12" y="{mid_y + 3:.1f}" fill="#64748B" font-size="9" font-family="JetBrains Mono,monospace">0</text>
        <text x="4" y="{height - pad_b + 3}" fill="#64748B" font-size="9" font-family="JetBrains Mono,monospace">-lim</text>
        <polyline fill="none" stroke="#38BDF8" stroke-width="2" points="{x_line}"/>
        <polyline fill="none" stroke="#F43F5E" stroke-width="2" points="{th_line}"/>
      </svg>
    </div>
    """


def render_live_simulation_hud(snap, model_arch="Shallow", total_params=17410):
    frame_b64 = encode_frame_jpeg_b64(snap["frame"], quality=86)
    status = snap["status"]
    status_label = snap.get("status_label", status)

    status_styles = {
        "running": ("badge-emerald", "dot-running"),
        "paused": ("badge-amber", "dot-paused"),
        "idle": ("badge-slate", "dot-idle"),
        "episode_done": ("badge-cyan", "dot-done"),
    }
    badge_cls, dot_cls = status_styles.get(status, ("badge-slate", "dot-idle"))

    x = snap["cart_position"]
    x_dot = snap["cart_velocity"]
    theta_rad = snap["pole_angle_rad"]
    theta_deg = snap["pole_angle_deg"]
    theta_dot = snap["pole_angular_velocity"]
    q_left = snap["q_left"]
    q_right = snap["q_right"]
    q_margin = abs(q_right - q_left)
    act = snap["action"]

    pos_pct = min(100.0, 100.0 * abs(x) / 2.4)
    ang_pct = min(100.0, 100.0 * abs(theta_rad) / 0.2095)
    pos_color = "#10B981" if pos_pct < 50 else ("#F59E0B" if pos_pct < 80 else "#F43F5E")
    ang_color = "#10B981" if ang_pct < 45 else ("#F59E0B" if ang_pct < 75 else "#F43F5E")

    left_cls = "q-active" if act == 0 else "q-inactive"
    right_cls = "q-active" if act == 1 else "q-inactive"
    left_tag = "SELECTED" if act == 0 else "ARGMAX" if (act is None and q_left >= q_right) else ""
    right_tag = "SELECTED" if act == 1 else "ARGMAX" if (act is None and q_right > q_left) else ""

    svg_chart = build_live_trajectory_svg(snap["trajectory"])

    img_html = (
        f'<img class="sim-viewport-img" src="data:image/jpeg;base64,{frame_b64}" '
        f'alt="Live Gymnasium CartPole-v1 Frame" />'
        if frame_b64
        else '<div style="padding:80px;color:#94A3B8;">Waiting for Gymnasium RGB frame...</div>'
    )

    st.markdown(
        f"""
        <div class="sim-grid">
          <div class="sim-panel">
            <div class="sim-panel-bar">
              <span><strong style="color:#E2E8F0;">GYMNASIUM CARTPOLE-V1</strong> &nbsp;|&nbsp; LIVE RGB RENDER &nbsp;|&nbsp; POLICY &epsilon; = 0.0</span>
              <span class="ai-badge {badge_cls}"><span class="pulse-dot {dot_cls}"></span>{html.escape(status_label)}</span>
            </div>
            <div class="sim-viewport-wrap">
              {img_html}
            </div>
            <div class="sim-strip">
              <div class="sim-mini-stat">
                <div class="sim-mini-lbl">Episode</div>
                <div class="sim-mini-val">#{snap['episode']} <span style="font-size:0.72rem;color:#64748B;">seed {snap['seed']}</span></div>
              </div>
              <div class="sim-mini-stat">
                <div class="sim-mini-lbl">Step</div>
                <div class="sim-mini-val">{snap['step']} <span style="font-size:0.72rem;color:#64748B;">/ 500</span></div>
              </div>
              <div class="sim-mini-stat">
                <div class="sim-mini-lbl">Current Reward</div>
                <div class="sim-mini-val" style="color:#10B981;">+{snap['current_reward']:.1f}</div>
              </div>
              <div class="sim-mini-stat">
                <div class="sim-mini-lbl">Total Reward</div>
                <div class="sim-mini-val" style="color:#38BDF8;">{snap['total_reward']:.1f}</div>
              </div>
            </div>
          </div>

          <div class="sim-panel">
            <div class="sim-panel-bar">
              <span><strong style="color:#E2E8F0;">LIVE AGENT TELEMETRY</strong></span>
              <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;">{html.escape(model_arch)} DQN &bull; {total_params:,} params</span>
            </div>
            <div class="telemetry-body">
              <div class="state-grid">
                <div class="state-cell">
                  <div class="state-cell-lbl">Cart Position (x)</div>
                  <div class="state-cell-val">{x:+.4f} m</div>
                  <div class="state-cell-sub">Limit: &plusmn;2.400 m</div>
                </div>
                <div class="state-cell">
                  <div class="state-cell-lbl">Cart Velocity (x&#775;)</div>
                  <div class="state-cell-val">{x_dot:+.4f} m/s</div>
                  <div class="state-cell-sub">Horizontal speed</div>
                </div>
                <div class="state-cell">
                  <div class="state-cell-lbl">Pole Angle (&theta;)</div>
                  <div class="state-cell-val">{theta_rad:+.4f} rad</div>
                  <div class="state-cell-sub">{theta_deg:+.2f}&deg; (Limit: &plusmn;12.0&deg;)</div>
                </div>
                <div class="state-cell">
                  <div class="state-cell-lbl">Pole Ang. Velocity (&theta;&#775;)</div>
                  <div class="state-cell-val">{theta_dot:+.4f} rad/s</div>
                  <div class="state-cell-sub">Tipping rate</div>
                </div>
              </div>

              <div class="meter-row">
                <div class="meter-hdr">
                  <span>Track Margin (|x| / 2.4 m)</span>
                  <span style="font-family:'JetBrains Mono',monospace;">{pos_pct:.1f}%</span>
                </div>
                <div class="meter-track">
                  <div class="meter-fill" style="width:{pos_pct:.1f}%;background:{pos_color};"></div>
                </div>
              </div>
              <div class="meter-row">
                <div class="meter-hdr">
                  <span>Balance Margin (|&theta;| / 12&deg;)</span>
                  <span style="font-family:'JetBrains Mono',monospace;">{ang_pct:.1f}%</span>
                </div>
                <div class="meter-track">
                  <div class="meter-fill" style="width:{ang_pct:.1f}%;background:{ang_color};"></div>
                </div>
              </div>

              <div class="q-box">
                <div style="display:flex;justify-content:space-between;font-size:0.71rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.07em;font-weight:600;">
                  <span>Trained DQN Q-Values &amp; Action</span>
                  <span style="color:#CBD5E1;">Action: {html.escape(snap['action_label'])}</span>
                </div>
                <div class="q-row {left_cls}">
                  <span>Action 0 &mdash; Push Left</span>
                  <span>{q_left:8.2f} <span style="font-size:0.68rem;color:#38BDF8;margin-left:6px;">{left_tag}</span></span>
                </div>
                <div class="q-row {right_cls}">
                  <span>Action 1 &mdash; Push Right</span>
                  <span>{q_right:8.2f} <span style="font-size:0.68rem;color:#38BDF8;margin-left:6px;">{right_tag}</span></span>
                </div>
                <div style="font-size:0.71rem;color:#64748B;margin-top:6px;text-align:right;font-family:'JetBrains Mono',monospace;">
                  Advantage |Q(R) &minus; Q(L)| = {q_margin:.3f}
                </div>
              </div>

              {svg_chart}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_policy_and_q_grids(q_network, n=48):
    """Evaluate Q-values and greedy actions over a zero-velocity (position, angle) grid."""
    positions = np.linspace(-2.4, 2.4, n)
    angles = np.linspace(-0.2095, 0.2095, n)
    states = np.array([[p, 0.0, a, 0.0] for p in positions for a in angles], dtype=np.float32)
    with torch.no_grad():
        q = q_network(torch.as_tensor(states)).numpy().reshape(n, n, 2)
    policy = q.argmax(axis=2)
    return positions, angles, q, policy
