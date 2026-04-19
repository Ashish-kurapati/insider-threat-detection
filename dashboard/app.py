"""
dashboard/app.py
----------------
Insider Threat Detection — Premium Streamlit Dashboard

Design system
-------------
  Background  : #060818  (deep space navy)
  Cyan        : #00d4ff  (data flow / scanning)
  Emerald     : #10b981  (NORMAL / safe)
  Amber       : #f59e0b  (borderline / warning)
  Crimson     : #ef4444  (HIGH / threat)
  Violet      : #8b5cf6  (AI / model intelligence)
  Cards       : glassmorphism (backdrop-filter: blur + rgba borders)

Run
---
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Config — load from .env (falls back to hard-coded defaults)
# ---------------------------------------------------------------------------
load_dotenv()

API_URL         = os.getenv("API_URL",      "http://127.0.0.1:8000/analyze")
HEALTH_URL      = os.getenv("HEALTH_URL",   "http://127.0.0.1:8000/health")
METADATA_URL    = os.getenv("METADATA_URL", "http://127.0.0.1:8000/metadata")
STATS_URL       = os.getenv("STATS_URL",    "http://127.0.0.1:8000/stats")
RETRAIN_URL     = os.getenv("RETRAIN_URL",  "http://127.0.0.1:8000/retrain")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "5"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("dashboard")

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ActivityPayload:
    login_hour:       int
    files_accessed:   int
    data_download_mb: float
    device_change:    int
    ip_change:        int

    def to_dict(self) -> dict[str, Any]:
        return {
            "login_hour":       self.login_hour,
            "files_accessed":   self.files_accessed,
            "data_download_mb": self.data_download_mb,
            "device_change":    self.device_change,
            "ip_change":        self.ip_change,
        }


@dataclass
class AnalysisResult:
    risk_score:            float
    risk_level:            str
    message:               str
    feature_contributions: dict = field(default_factory=dict)
    timestamp:             str  = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))

# ---------------------------------------------------------------------------
# CSS — full design system
# ---------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & base ─────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background: #060818 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    color: #e2e8f0 !important;
}

/* Animated gradient mesh background */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background:
        radial-gradient(ellipse 80% 60% at 10% 0%,   rgba(0,212,255,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 90% 10%,  rgba(139,92,246,0.08) 0%, transparent 60%),
        radial-gradient(ellipse 50% 70% at 50% 100%, rgba(16,185,129,0.05) 0%, transparent 60%);
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ───────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: rgba(8, 12, 30, 0.95) !important;
    border-right: 1px solid rgba(0,212,255,0.12) !important;
    backdrop-filter: blur(20px);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }

/* Sidebar label styling */
[data-testid="stSidebar"] label {
    color: #94a3b8 !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}

/* Sidebar inputs */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] select,
[data-testid="stSidebar"] [data-baseweb="select"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(0,212,255,0.15) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    transition: border-color 0.25s, box-shadow 0.25s !important;
}
[data-testid="stSidebar"] input:focus,
[data-testid="stSidebar"] [data-baseweb="select"]:focus-within {
    border-color: rgba(0,212,255,0.5) !important;
    box-shadow: 0 0 0 3px rgba(0,212,255,0.1) !important;
    outline: none !important;
}

/* Slider thumb glow */
[data-testid="stSidebar"] [role="slider"] {
    background: #00d4ff !important;
    box-shadow: 0 0 10px rgba(0,212,255,0.5) !important;
    transition: box-shadow 0.2s !important;
    cursor: pointer !important;
}
[data-testid="stSidebar"] [role="slider"]:hover {
    box-shadow: 0 0 18px rgba(0,212,255,0.8) !important;
    transform: scale(1.15) !important;
}

/* ── Buttons ───────────────────────────────────────────────────────────── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #0ea5e9 0%, #00d4ff 40%, #8b5cf6 100%) !important;
    color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.05em !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 24px !important;
    cursor: pointer !important;
    position: relative !important;
    overflow: hidden !important;
    transition: transform 0.2s, box-shadow 0.2s, opacity 0.2s !important;
    box-shadow: 0 4px 24px rgba(0,212,255,0.25) !important;
}
.stButton > button::after {
    content: '';
    position: absolute;
    top: -50%; left: -60%;
    width: 60%; height: 200%;
    background: rgba(255,255,255,0.12);
    transform: skewX(-20deg);
    transition: left 0.45s ease;
}
.stButton > button:hover::after { left: 120%; }
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(0,212,255,0.45) !important;
    opacity: 0.95 !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Download button ─────────────────────────────────────────────────── */
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
    box-shadow: 0 4px 20px rgba(16,185,129,0.25) !important;
}
[data-testid="stDownloadButton"] > button:hover {
    box-shadow: 0 8px 28px rgba(16,185,129,0.45) !important;
}

/* ── Simulation buttons ────────────────────────────────────────────────── */
.sim-label {
    font-size: 0.72rem;
    color: #334155;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
    margin-bottom: 8px;
    margin-top: 20px;
}

/* ── Simulation mode badge ─────────────────────────────────────────────── */
.sim-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.35);
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 0.75rem;
    color: #f59e0b;
    font-weight: 600;
    letter-spacing: 0.05em;
    margin-bottom: 12px;
    animation: pulse-sim 2s ease-in-out infinite;
}
.sim-badge .sim-dot {
    width: 7px; height: 7px;
    background: #f59e0b;
    border-radius: 50%;
    animation: pulse-dot 1.8s ease-in-out infinite;
}
@keyframes pulse-sim {
    0%,100% { box-shadow: 0 0 0 0 rgba(245,158,11,0.0); }
    50%      { box-shadow: 0 0 12px 2px rgba(245,158,11,0.2); }
}

/* ── Main content area ────────────────────────────────────────────────── */
.main .block-container {
    padding-top: 1.5rem !important;
    max-width: 1100px !important;
}

/* ── Hero ─────────────────────────────────────────────────────────────── */
.hero {
    background: linear-gradient(135deg,
        rgba(0,212,255,0.06) 0%,
        rgba(8,12,30,0.9)   40%,
        rgba(139,92,246,0.07) 100%);
    border: 1px solid rgba(0,212,255,0.18);
    border-radius: 20px;
    padding: 36px 40px 30px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -1px; left: -1px; right: -1px;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00d4ff, #8b5cf6, transparent);
    border-radius: 20px 20px 0 0;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00d4ff 0%, #a78bfa 60%, #10b981 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 8px 0;
    line-height: 1.2;
}
.hero-sub {
    color: #64748b;
    font-size: 0.95rem;
    margin: 0;
    line-height: 1.6;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0,212,255,0.08);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.75rem;
    color: #00d4ff;
    font-weight: 600;
    letter-spacing: 0.05em;
    margin-bottom: 14px;
}
.hero-badge .dot {
    width: 7px; height: 7px;
    background: #00d4ff;
    border-radius: 50%;
    animation: pulse-dot 1.8s ease-in-out infinite;
}
@keyframes pulse-dot {
    0%,100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.4; transform: scale(0.7); }
}

/* ── Status bar ───────────────────────────────────────────────────────── */
.status-bar {
    display: flex;
    gap: 12px;
    margin-bottom: 24px;
    flex-wrap: wrap;
}
.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 7px 14px;
    font-size: 0.78rem;
    color: #94a3b8;
    font-weight: 500;
    transition: border-color 0.25s, background 0.25s, transform 0.2s;
    cursor: default;
}
.status-chip:hover {
    border-color: rgba(0,212,255,0.3);
    background: rgba(0,212,255,0.06);
    transform: translateY(-1px);
}
.status-chip.ok    { border-color: rgba(16,185,129,0.25); }
.status-chip.ok .indicator    { background: #10b981; box-shadow: 0 0 8px rgba(16,185,129,0.6); }
.status-chip.warn  { border-color: rgba(245,158,11,0.25); }
.status-chip.warn .indicator  { background: #f59e0b; box-shadow: 0 0 8px rgba(245,158,11,0.6); }
.status-chip.error { border-color: rgba(239,68,68,0.25); }
.status-chip.error .indicator { background: #ef4444; box-shadow: 0 0 8px rgba(239,68,68,0.6); }
.indicator {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #475569;
    flex-shrink: 0;
}

/* ── Glass card ───────────────────────────────────────────────────────── */
.glass-card {
    background: rgba(14, 20, 42, 0.7);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 20px 22px;
    backdrop-filter: blur(16px);
    transition: border-color 0.3s, box-shadow 0.3s, transform 0.2s;
}
.glass-card:hover {
    border-color: rgba(0,212,255,0.2);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3), 0 0 0 1px rgba(0,212,255,0.05);
    transform: translateY(-2px);
}
.card-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 7px;
}
.card-label::before {
    content: '';
    display: inline-block;
    width: 14px; height: 2px;
    background: linear-gradient(90deg, #00d4ff, #8b5cf6);
    border-radius: 2px;
}

/* ── Result card ──────────────────────────────────────────────────────── */
.result-card {
    border-radius: 16px;
    padding: 26px 30px;
    text-align: center;
    margin-top: 22px;
    position: relative;
    overflow: hidden;
    animation: slide-up 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}
.result-card::before {
    content: '';
    position: absolute;
    inset: 0;
    opacity: 0.12;
    background: radial-gradient(ellipse at 50% 0%, currentColor 0%, transparent 70%);
}
.result-card.normal {
    background: rgba(16,185,129,0.07);
    border: 1px solid rgba(16,185,129,0.3);
    color: #10b981;
    box-shadow: 0 0 40px rgba(16,185,129,0.08), inset 0 1px 0 rgba(16,185,129,0.15);
}

/* HIGH risk — slide-up then continuous pulse glow */
@keyframes threat-pulse {
    0%,100% {
        box-shadow: 0 0 30px rgba(239,68,68,0.12),
                    inset 0 1px 0 rgba(239,68,68,0.2);
        border-color: rgba(239,68,68,0.35);
    }
    50% {
        box-shadow: 0 0 60px rgba(239,68,68,0.38),
                    0 0 100px rgba(239,68,68,0.10),
                    inset 0 1px 0 rgba(239,68,68,0.45);
        border-color: rgba(239,68,68,0.7);
    }
}
.result-card.high {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.35);
    color: #ef4444;
    animation: slide-up 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards,
               threat-pulse 2s ease-in-out 0.5s infinite;
}

.result-title {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    margin: 0 0 6px 0;
}
.result-msg {
    font-size: 0.88rem;
    opacity: 0.7;
    font-weight: 400;
    margin-top: 6px;
}

/* ── Metric chips row ─────────────────────────────────────────────────── */
.metrics-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 16px;
}
.metric-chip {
    background: rgba(14,20,42,0.8);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 16px 14px;
    text-align: center;
    transition: border-color 0.25s, transform 0.2s, box-shadow 0.25s;
    cursor: default;
}
.metric-chip:hover {
    border-color: rgba(0,212,255,0.25);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0,212,255,0.1);
}
.metric-chip .m-label {
    font-size: 0.67rem;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
}
.metric-chip .m-value {
    font-size: 1.25rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-top: 5px;
    font-family: 'JetBrains Mono', monospace;
}
.metric-chip .m-value.high   { color: #ef4444; }
.metric-chip .m-value.normal { color: #10b981; }
.metric-chip .m-value.mono   { color: #00d4ff; }

/* ── Section divider ──────────────────────────────────────────────────── */
.section-divider {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 26px 0 14px;
}
.section-divider .sd-text {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #334155;
    white-space: nowrap;
}
.section-divider::before,
.section-divider::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,212,255,0.2), transparent);
}

/* ── History table ────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.06) !important;
}
[data-testid="stDataFrame"] table {
    background: rgba(8,12,30,0.8) !important;
}
[data-testid="stDataFrame"] th {
    background: rgba(0,212,255,0.06) !important;
    color: #64748b !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    border-bottom: 1px solid rgba(0,212,255,0.12) !important;
}
[data-testid="stDataFrame"] td {
    color: #cbd5e1 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.82rem !important;
    border-bottom: 1px solid rgba(255,255,255,0.04) !important;
}
[data-testid="stDataFrame"] tr:hover td {
    background: rgba(0,212,255,0.04) !important;
}

/* ── Alerts / info boxes ──────────────────────────────────────────────── */
[data-testid="stAlert"] {
    background: rgba(239,68,68,0.08) !important;
    border: 1px solid rgba(239,68,68,0.25) !important;
    border-radius: 12px !important;
    color: #fca5a5 !important;
}
[data-testid="stInfo"] {
    background: rgba(0,212,255,0.06) !important;
    border: 1px solid rgba(0,212,255,0.2) !important;
    border-radius: 12px !important;
    color: #7dd3fc !important;
}

/* ── Spinner ──────────────────────────────────────────────────────────── */
[data-testid="stSpinner"] > div {
    border-top-color: #00d4ff !important;
}

/* ── Scrollbar ────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(0,212,255,0.2); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0,212,255,0.4); }

/* ── Expander (model controls) ────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: rgba(8,12,30,0.6) !important;
    border: 1px solid rgba(0,212,255,0.1) !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary {
    color: #64748b !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
}

/* ── Interactive element cursors ─────────────────────────────────────── */
button, [role="slider"], select, input,
[data-testid="stSelectbox"], label,
.metric-chip, .status-chip, .glass-card {
    cursor: pointer;
}
button:hover, [role="button"]:hover,
[data-testid="stSelectbox"]:hover,
input[type="number"]:hover {
    filter: brightness(1.05);
}

/* ── Plotly modebar ───────────────────────────────────────────────────── */
.js-plotly-plot .plotly .modebar {
    background: rgba(8,12,30,0.8) !important;
    border-radius: 8px !important;
}
.js-plotly-plot .plotly .modebar-btn path {
    fill: #475569 !important;
}
.js-plotly-plot .plotly .modebar-btn:hover path {
    fill: #00d4ff !important;
}

/* ── Sidebar logo ─────────────────────────────────────────────────────── */
.sidebar-logo {
    text-align: center;
    padding: 8px 0 20px;
}
.sidebar-logo .logo-icon {
    font-size: 2.8rem;
    filter: drop-shadow(0 0 16px rgba(0,212,255,0.5));
    display: block;
    margin-bottom: 6px;
}
.sidebar-logo .logo-text {
    font-size: 1rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00d4ff, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.sidebar-logo .logo-ver {
    font-size: 0.68rem;
    color: #334155;
    letter-spacing: 0.08em;
    margin-top: 2px;
}

/* ── Animations ───────────────────────────────────────────────────────── */
@keyframes slide-up {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fade-in {
    from { opacity: 0; }
    to   { opacity: 1; }
}
.fade-in { animation: fade-in 0.5s ease forwards; }
</style>
"""

# ---------------------------------------------------------------------------
# Plotly chart builders
# ---------------------------------------------------------------------------

def _chart_layout(height: int = 240) -> dict:
    """Shared Plotly layout defaults — dark, no borders, clean."""
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Space Grotesk, sans-serif", color="#64748b"),
        margin=dict(t=10, b=10, l=10, r=10),
        height=height,
    )


def build_gauge(risk_score: float, risk_level: str) -> go.Figure:
    """Glowing risk-score gauge."""
    clamped       = max(-0.5, min(0.5, risk_score))
    display_value = round((clamped + 0.5) * 100, 1)

    bar_color = "#ef4444" if risk_level == "HIGH" else "#10b981"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=display_value,
        number=dict(
            suffix=" pts",
            font=dict(size=32, color="#e2e8f0", family="JetBrains Mono"),
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickfont=dict(color="#334155", size=10),
                tickwidth=1,
                tickcolor="#1e293b",
                nticks=6,
            ),
            bar=dict(color=bar_color, thickness=0.28),
            bgcolor="rgba(14,20,42,0.0)",
            borderwidth=0,
            steps=[
                dict(range=[0,  40], color="rgba(16,185,129,0.08)"),
                dict(range=[40, 65], color="rgba(245,158,11,0.08)"),
                dict(range=[65,100], color="rgba(239,68,68,0.10)"),
            ],
            threshold=dict(
                line=dict(color="rgba(255,255,255,0.3)", width=2),
                thickness=0.75,
                value=50,
            ),
        ),
    ))
    fig.update_layout(
        **_chart_layout(230),
        annotations=[dict(
            text=risk_level,
            x=0.5, y=0.22,
            showarrow=False,
            font=dict(size=13, color=bar_color, family="Space Grotesk"),
        )],
    )
    return fig


def build_radar(payload: ActivityPayload) -> go.Figure:
    """Normalised feature radar — violet fill, cyan border."""
    norm_ranges = {
        "login_hour":       (0, 23),
        "files_accessed":   (0, 200),
        "data_download_mb": (0, 1000),
        "device_change":    (0, 1),
        "ip_change":        (0, 1),
    }
    labels = ["Login Hour", "Files", "Download", "Device Δ", "IP Δ"]
    raw    = payload.to_dict()
    values = [
        round((raw[k] - lo) / max(hi - lo, 1) * 100, 1)
        for k, (lo, hi) in norm_ranges.items()
    ]
    labels_c = labels + [labels[0]]
    values_c = values + [values[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values_c,
        theta=labels_c,
        fill="toself",
        fillcolor="rgba(139,92,246,0.12)",
        line=dict(color="#00d4ff", width=2.5),
        marker=dict(color="#00d4ff", size=7,
                    line=dict(color="#8b5cf6", width=1.5)),
    ))
    fig.update_layout(
        **_chart_layout(230),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(color="#1e293b", size=9),
                gridcolor="rgba(255,255,255,0.05)",
                linecolor="rgba(255,255,255,0.07)",
            ),
            angularaxis=dict(
                tickfont=dict(color="#64748b", size=11),
                gridcolor="rgba(255,255,255,0.05)",
                linecolor="rgba(255,255,255,0.07)",
            ),
        ),
        showlegend=False,
    )
    return fig


def build_history_line(history: list[dict]) -> go.Figure:
    """Line + area score timeline — replaces bar chart for a richer feel."""
    timestamps = [h["Time"] for h in history]
    scores     = [float(h["Score"]) for h in history]
    levels     = [h["Level"] for h in history]
    colors     = ["#ef4444" if lvl == "HIGH" else "#10b981" for lvl in levels]

    fig = go.Figure()

    # Gradient fill area
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=scores,
        fill="tozeroy",
        fillcolor="rgba(0,212,255,0.06)",
        line=dict(color="#00d4ff", width=2.5),
        mode="lines+markers",
        marker=dict(
            color=colors,
            size=10,
            line=dict(color="rgba(255,255,255,0.2)", width=1.5),
            symbol="circle",
        ),
        hovertemplate="<b>%{x}</b><br>Score: %{y:.4f}<extra></extra>",
    ))

    # Risk threshold reference line
    fig.add_hline(
        y=0,
        line=dict(color="rgba(239,68,68,0.45)", width=1.5, dash="dot"),
        annotation_text="Risk Threshold",
        annotation_font=dict(color="#ef4444", size=9),
        annotation_position="bottom right",
    )

    fig.update_layout(
        **_chart_layout(200),
        xaxis=dict(showgrid=False, tickfont=dict(size=9, color="#334155")),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            zerolinecolor="rgba(255,255,255,0.1)",
            tickfont=dict(size=9),
        ),
    )
    return fig


def build_shap_chart(contributions: dict[str, float]) -> go.Figure:
    """Horizontal bar chart of SHAP feature contributions for HIGH-risk records."""
    # Sort by absolute impact descending
    sorted_items = sorted(contributions.items(), key=lambda x: abs(x[1]))
    labels = [item[0].replace("_", " ").title() for item in sorted_items]
    values = [item[1] for item in sorted_items]
    colors = ["#ef4444" if v > 0 else "#10b981" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        marker_line_width=0,
        opacity=0.85,
        text=[f"{v:+.4f}" for v in values],
        textposition="auto",
        textfont=dict(family="JetBrains Mono", size=10, color="#e2e8f0"),
        hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<extra></extra>",
    ))

    fig.add_vline(
        x=0,
        line=dict(color="rgba(255,255,255,0.2)", width=1),
    )

    fig.update_layout(
        **_chart_layout(220),
        xaxis=dict(
            title=dict(
                text="← Reduces Risk   |   Increases Risk →",
                font=dict(size=9, color="#475569"),
            ),
            gridcolor="rgba(255,255,255,0.04)",
            tickfont=dict(size=9),
            zeroline=False,
        ),
        yaxis=dict(tickfont=dict(size=10, color="#94a3b8")),
        bargap=0.3,
    )
    return fig


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def call_analyze(payload: ActivityPayload) -> AnalysisResult:
    resp = requests.post(API_URL, json=payload.to_dict(), timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    d = resp.json()
    return AnalysisResult(
        risk_score=float(d["risk_score"]),
        risk_level=str(d["risk_level"]),
        message=str(d["message"]),
        feature_contributions=d.get("feature_contributions") or {},
    )


def check_backend() -> dict:
    """Return health dict or {} on failure."""
    try:
        r = requests.get(HEALTH_URL, timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def fetch_metadata() -> dict:
    try:
        r = requests.get(METADATA_URL, timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def fetch_stats() -> dict:
    """Return server-side lifetime scoring statistics or {} on failure."""
    try:
        r = requests.get(STATS_URL, timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


# ---------------------------------------------------------------------------
# Component renderers
# ---------------------------------------------------------------------------

def render_sidebar() -> tuple[ActivityPayload, bool, bool, bool]:
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-logo">
            <span class="logo-icon">🛡️</span>
            <div class="logo-text">ThreatSense</div>
            <div class="logo-ver">v2.1 · AI-Powered</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(
            '<p style="font-size:0.78rem;color:#334155;text-transform:uppercase;'
            'letter-spacing:.1em;font-weight:600;margin-bottom:16px;">Activity Parameters</p>',
            unsafe_allow_html=True,
        )

        # Resolve defaults from sim preset if triggered last run
        sim = st.session_state.get("sim_payload") or {}
        default_hour   = sim.get("login_hour",       10)
        default_files  = sim.get("files_accessed",   20)
        default_dl     = sim.get("data_download_mb", 50.0)
        default_device = sim.get("device_change",    0)
        default_ip     = sim.get("ip_change",        0)

        login_hour = st.slider(
            "🕐 Login Hour", 0, 23, default_hour,
            help="Session start hour in 24-hour format."
        )
        files_accessed = st.number_input(
            "📂 Files Accessed", 0, 200, default_files, step=1,
            help="Unique files opened during this session."
        )
        data_download_mb = st.number_input(
            "📥 Data Downloaded (MB)", 0.0, 1000.0, default_dl, step=5.0,
            help="Total data transferred out in megabytes."
        )
        device_change = st.selectbox(
            "💻 Device Changed?", [0, 1],
            index=default_device,
            format_func=lambda x: "✅  Same device" if x == 0 else "⚠️  New device",
            help="Did the user log in from a different device?"
        )
        ip_change = st.selectbox(
            "🌐 IP Changed?", [0, 1],
            index=default_ip,
            format_func=lambda x: "✅  Same IP" if x == 0 else "⚠️  New IP",
            help="Did the user connect from a different IP address?"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        clicked = st.button("🔍  Analyze Risk", use_container_width=True)

        # ── Simulation buttons ──────────────────────────────────────────
        st.markdown(
            '<p class="sim-label">⚡ Quick Simulation</p>',
            unsafe_allow_html=True,
        )
        col_atk, col_norm = st.columns(2)
        with col_atk:
            sim_attack = st.button(
                "🔴 Attack",
                use_container_width=True,
                help="Auto-fill with a high-risk insider threat profile.",
            )
        with col_norm:
            sim_normal = st.button(
                "🟢 Normal",
                use_container_width=True,
                help="Auto-fill with a typical low-risk user activity profile.",
            )

        # ── Model Controls (collapsible) ───────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("⚙️  Model Controls"):
            st.markdown(
                '<p style="font-size:0.72rem;color:#475569;margin-bottom:8px;">'
                'Retrain the model on the existing activity_logs.csv '
                'and hot-reload it — no server restart required.</p>',
                unsafe_allow_html=True,
            )
            if st.button("🔁 Retrain Model", use_container_width=True):
                with st.spinner("Retraining… this may take a moment."):
                    try:
                        r = requests.post(RETRAIN_URL, timeout=120)
                        if r.status_code == 200:
                            st.success("✅ Model retrained and reloaded!")
                        else:
                            st.error(f"Retrain failed ({r.status_code}): {r.text[:200]}")
                    except requests.ConnectionError:
                        st.error("❌ Cannot reach backend. Is uvicorn running?")
                    except Exception as exc:
                        st.error(f"Unexpected error: {exc}")

        # Footer
        st.markdown("""
        <div style="margin-top:32px;padding-top:16px;border-top:1px solid rgba(255,255,255,0.05);
                    text-align:center;">
            <span style="font-size:0.68rem;color:#1e293b;letter-spacing:.06em;">
                INSIDER THREAT DETECTION<br>© 2026 ThreatSense
            </span>
        </div>
        """, unsafe_allow_html=True)

    return (
        ActivityPayload(
            login_hour=int(login_hour),
            files_accessed=int(files_accessed),
            data_download_mb=float(data_download_mb),
            device_change=int(device_change),
            ip_change=int(ip_change),
        ),
        clicked,
        sim_attack,
        sim_normal,
    )


def render_hero(health: dict) -> None:
    model_ok = health.get("model_loaded", False)
    api_ok   = bool(health)

    api_cls = "ok"    if api_ok    else "error"
    api_lbl = "API Online" if api_ok   else "API Offline"
    mdl_cls = "ok"    if model_ok  else "warn"
    mdl_lbl = "Model Loaded" if model_ok else "Model Not Loaded"

    st.markdown(f"""
    <div class="hero fade-in">
        <div class="hero-badge">
            <span class="dot"></span>
            REAL-TIME THREAT ANALYSIS
        </div>
        <h1 class="hero-title">🛡️ Insider Threat Detection</h1>
        <p class="hero-sub">
            AI-powered anomaly scoring using an <strong style="color:#8b5cf6">Isolation Forest</strong>
            model. Configure user activity parameters in the sidebar and hit
            <strong style="color:#00d4ff">Analyze Risk</strong> to get an instant risk assessment.
            HIGH-risk results include a <strong style="color:#ef4444">SHAP explanation</strong>.
        </p>
    </div>
    <div class="status-bar">
        <div class="status-chip {api_cls}">
            <span class="indicator"></span> {api_lbl}
        </div>
        <div class="status-chip {mdl_cls}">
            <span class="indicator"></span> {mdl_lbl}
        </div>
        <div class="status-chip">
            <span class="indicator" style="background:#8b5cf6;box-shadow:0 0 8px rgba(139,92,246,.6)"></span>
            IsolationForest · sklearn
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_stats_row(server_stats: dict) -> None:
    """Show server-side lifetime scoring totals beneath the hero."""
    if not server_stats:
        return

    total     = server_stats.get("total", 0)
    high      = server_stats.get("high", 0)
    normal    = server_stats.get("normal", 0)
    high_rate = server_stats.get("high_rate", 0.0)

    st.markdown("""
    <div class="section-divider"><span class="sd-text">Server Statistics</span></div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value, color in [
        (c1, "Total Analyzed", str(total),                "#94a3b8"),
        (c2, "HIGH Risk",      str(high),                 "#ef4444"),
        (c3, "Normal",         str(normal),               "#10b981"),
        (c4, "Threat Rate",    f"{high_rate:.1%}",        "#f59e0b"),
    ]:
        col.markdown(f"""
        <div class="metric-chip">
            <div class="m-label">{label}</div>
            <div class="m-value" style="font-size:.95rem;color:{color}">{value}</div>
        </div>
        """, unsafe_allow_html=True)


def render_charts(result: AnalysisResult, payload: ActivityPayload) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="glass-card"><div class="card-label">Risk Gauge</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            build_gauge(result.risk_score, result.risk_level),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown(
            '<div class="glass-card"><div class="card-label">Feature Profile</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            build_radar(payload),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)


def render_result(result: AnalysisResult) -> None:
    css_class = "high" if result.risk_level == "HIGH" else "normal"
    icon      = "⚠️" if result.risk_level == "HIGH" else "✅"
    score_cls = "high" if result.risk_level == "HIGH" else "normal"

    st.markdown(f"""
    <div class="result-card {css_class}">
        <div class="result-title">{icon} &nbsp;{result.risk_level} RISK</div>
        <div class="result-msg">{result.message}</div>
    </div>
    <div class="metrics-row">
        <div class="metric-chip">
            <div class="m-label">Raw Score</div>
            <div class="m-value mono">{result.risk_score:+.4f}</div>
        </div>
        <div class="metric-chip">
            <div class="m-label">Risk Level</div>
            <div class="m-value {score_cls}">{result.risk_level}</div>
        </div>
        <div class="metric-chip">
            <div class="m-label">Assessed At</div>
            <div class="m-value" style="font-size:.95rem">{result.timestamp}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_shap(result: AnalysisResult) -> None:
    """SHAP feature contribution chart — shown only for HIGH-risk results."""
    if result.risk_level != "HIGH" or not result.feature_contributions:
        return

    st.markdown("""
    <div class="section-divider"><span class="sd-text">⚠️ Feature Contribution Analysis</span></div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="glass-card"><div class="card-label">Why Is This HIGH Risk? — SHAP Contributions</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-size:0.8rem;color:#475569;margin:0 0 10px 0;">'
        'Red bars = features that <strong style="color:#ef4444">increased</strong> the anomaly score. '
        'Green bars = features that <strong style="color:#10b981">suppressed</strong> it.</p>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        build_shap_chart(result.feature_contributions),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_metadata(meta: dict) -> None:
    if not meta:
        return
    trained_at    = meta.get("trained_at", "—")[:19].replace("T", " ")
    n_samples     = meta.get("n_samples_trained", "—")
    contamination = meta.get("contamination", "—")
    n_est         = meta.get("n_estimators", "—")

    st.markdown("""
    <div class="section-divider"><span class="sd-text">Model Intelligence</span></div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in [
        (c1, "Trained At",       trained_at),
        (c2, "Training Samples", f"{n_samples:,}" if isinstance(n_samples, int) else n_samples),
        (c3, "Contamination",    contamination),
        (c4, "Estimators",       n_est),
    ]:
        col.markdown(f"""
        <div class="metric-chip">
            <div class="m-label">{label}</div>
            <div class="m-value" style="font-size:.9rem;color:#94a3b8">{value}</div>
        </div>
        """, unsafe_allow_html=True)


def render_history(history: list[dict]) -> None:
    if not history:
        return

    import pandas as pd

    st.markdown("""
    <div class="section-divider"><span class="sd-text">Score Timeline</span></div>
    """, unsafe_allow_html=True)

    # ── Action buttons ──────────────────────────────────────────────────
    col_exp, col_clr = st.columns([4, 1])
    with col_exp:
        df_export  = pd.DataFrame(history)
        csv_bytes  = df_export.to_csv(index=False).encode("utf-8")
        filename   = f"threat_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        st.download_button(
            "⬇️ Download Session Log",
            data=csv_bytes,
            file_name=filename,
            mime="text/csv",
            use_container_width=True,
        )
    with col_clr:
        if st.button("🗑 Clear", use_container_width=True, help="Reset session history"):
            st.session_state.history      = []
            st.session_state.last_result  = None
            st.session_state.last_payload = None
            st.session_state.sim_mode     = None
            st.session_state.sim_payload  = None
            st.rerun()

    # ── Line + area chart ───────────────────────────────────────────────
    st.markdown(
        '<div class="glass-card"><div class="card-label">Risk Score Over Session</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        build_history_line(history),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Session log table ───────────────────────────────────────────────
    st.markdown("""
    <div class="section-divider"><span class="sd-text">Session Log</span></div>
    """, unsafe_allow_html=True)

    df = pd.DataFrame(history)
    df.index = range(1, len(df) + 1)
    df.index.name = "#"
    st.dataframe(df, use_container_width=True)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

SIM_ATTACK_PRESET = {
    "login_hour": 2,
    "files_accessed": 175,
    "data_download_mb": 920.0,
    "device_change": 1,
    "ip_change": 1,
}
SIM_NORMAL_PRESET = {
    "login_hour": 10,
    "files_accessed": 18,
    "data_download_mb": 45.0,
    "device_change": 0,
    "ip_change": 0,
}


def _init_state() -> None:
    st.session_state.setdefault("history",      [])
    st.session_state.setdefault("last_result",  None)
    st.session_state.setdefault("last_payload", None)
    st.session_state.setdefault("sim_mode",     None)   # "attack" | "normal" | None
    st.session_state.setdefault("sim_payload",  None)


def _save(payload: ActivityPayload, result: AnalysisResult) -> None:
    st.session_state.last_result  = result
    st.session_state.last_payload = payload
    st.session_state.history.append({
        "Time":     result.timestamp,
        "Login Hr": payload.login_hour,
        "Files":    payload.files_accessed,
        "DL (MB)":  payload.data_download_mb,
        "Device Δ": "Yes" if payload.device_change else "No",
        "IP Δ":     "Yes" if payload.ip_change else "No",
        "Score":    f"{result.risk_score:+.4f}",
        "Level":    result.risk_level,
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="ThreatSense — Insider Threat Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    _init_state()

    payload, clicked, sim_attack, sim_normal = render_sidebar()
    health       = check_backend()
    meta         = fetch_metadata()
    server_stats = fetch_stats()

    render_hero(health)

    # ── Handle simulation button clicks ────────────────────────────────
    if sim_attack:
        st.session_state.sim_payload = SIM_ATTACK_PRESET.copy()
        st.session_state.sim_mode    = "attack"
        payload = ActivityPayload(**SIM_ATTACK_PRESET)
        clicked = True

    if sim_normal:
        st.session_state.sim_payload = SIM_NORMAL_PRESET.copy()
        st.session_state.sim_mode    = "normal"
        payload = ActivityPayload(**SIM_NORMAL_PRESET)
        clicked = True

    # ── Simulation mode banner ──────────────────────────────────────────
    if st.session_state.sim_mode == "attack":
        st.markdown("""
        <div class="sim-badge">
            <span class="sim-dot"></span>
            SIMULATION MODE &nbsp;·&nbsp; HIGH-RISK ATTACK PROFILE
        </div>
        """, unsafe_allow_html=True)
    elif st.session_state.sim_mode == "normal":
        st.markdown("""
        <div class="sim-badge" style="background:rgba(16,185,129,0.08);border-color:rgba(16,185,129,0.35);color:#10b981;">
            <span class="sim-dot" style="background:#10b981;"></span>
            SIMULATION MODE &nbsp;·&nbsp; NORMAL ACTIVITY PROFILE
        </div>
        """, unsafe_allow_html=True)

    if clicked:
        if not health:
            st.error(
                "**Backend offline.** Start the FastAPI server first:\n"
                "```\nuvicorn backend.main:app --reload\n```"
            )
            return

        spinner_msg = "Simulating threat scenario…" if st.session_state.sim_mode else "Analyzing activity…"
        with st.spinner(spinner_msg):
            try:
                result = call_analyze(payload)
            except requests.ConnectionError:
                st.error("❌ Cannot reach backend. Is uvicorn running?")
                return
            except requests.HTTPError as exc:
                st.error(f"⚠️ API error {exc.response.status_code}: {exc.response.text}")
                return
            except (KeyError, ValueError) as exc:
                st.error(f"⚠️ Unexpected response format: {exc}")
                return

        # Clear sim mode after a manual analyze click (not sim buttons)
        if not sim_attack and not sim_normal:
            st.session_state.sim_mode    = None
            st.session_state.sim_payload = None

        _save(payload, result)
        logger.info("Scored | score=%.4f level=%s", result.risk_score, result.risk_level)

        # Refresh stats after new analysis
        server_stats = fetch_stats()

    # Always render last result if available
    if st.session_state.last_result:
        render_charts(st.session_state.last_result, st.session_state.last_payload)
        render_result(st.session_state.last_result)
        render_shap(st.session_state.last_result)       # HIGH risk only
    else:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;color:#1e293b;">
            <div style="font-size:3rem;margin-bottom:12px;filter:grayscale(0.3)">🛡️</div>
            <div style="font-size:1rem;font-weight:600;color:#334155">
                Configure parameters and click <span style="color:#00d4ff">Analyze Risk</span> to begin,
                or use <span style="color:#f59e0b">⚡ Quick Simulation</span> for instant presets.
            </div>
        </div>
        """, unsafe_allow_html=True)

    render_stats_row(server_stats)
    render_metadata(meta)
    render_history(st.session_state.history)


if __name__ == "__main__":
    main()