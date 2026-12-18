"""Shared data loading, formatting and visual theme for the TransferLab dashboard.

The app only READS finalized outputs in data/app/ (built by scripts/build_app_data.py).
It never trains or runs the model.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
APP_DATA = ROOT / "data" / "app"

# ------------------------------------------------------------------ palette: 8-bit night match
INK = "#F4F1E8"           # cream text
INK_2 = "#C9C6D9"
MUTED = "#8C8AA8"
GRID = "#2E3260"
SURFACE = "#1B1E3F"       # panels
PAGE = "#10122B"          # background
FORECAST = "#4FA3FF"      # model price
BAND_80 = "#2F5E9E"
BAND_90 = "#22385F"
ACTUAL = "#FF8A3D"        # market / what happened
NAIVE = "#8C8AA8"
GOLD = "#FFD23F"          # stats price, highlights
GOOD = "#4CD964"
CRITICAL = "#FF5C5C"
PIXEL = "'Press Start 2P', monospace"

POSITIONS = ["Attack", "Midfield", "Defender", "Goalkeeper"]
AGE_BANDS = ["<20", "20-22", "23-25", "26-29", "30+"]
VALUE_BANDS = ["<€1M", "€1-5M", "€5-10M", "€10-25M", "€25-50M", "€50M+"]

STAT_LABELS = {
    "expected_goals_per_90": "Expected goals",
    "expected_assists_per_90": "Expected assists",
    "attack_shots_per_90": "Shots",
    "attack_shots_on_target_per_90": "Shots on target",
    "attack_touches_box_per_90": "Touches in opposition box",
    "attack_successful_dribbles_per_90": "Successful dribbles",
    "midfield_key_passes_per_90": "Key passes",
    "midfield_through_balls_per_90": "Through balls",
    "midfield_passes_per_90": "Successful short passes",
    "midfield_recoveries_per_90": "Ball recoveries",
    "midfield_tackles_won_per_90": "Tackles won",
    "midfield_ground_duels_won_per_90": "Ground duels won",
    "defender_tackles_won_per_90": "Tackles won",
    "defender_interceptions_per_90": "Interceptions",
    "defender_clearances_per_90": "Clearances",
    "defender_aerial_duels_won_per_90": "Aerial duels won",
    "defender_ground_duels_won_per_90": "Ground duels won",
    "defender_passes_per_90": "Successful short passes",
    "goalkeeper_saves_per_90": "Saves",
    "goalkeeper_goals_prevented_per_90": "Goals prevented",
    "goalkeeper_clean_sheet_pct": "Clean-sheet rate (%)",
    "goalkeeper_high_claims_per_90": "High claims",
    "goalkeeper_long_ball_accuracy": "Long-ball accuracy (%)",
}
POSITION_STATS = {
    "Attack": ["expected_goals_per_90", "expected_assists_per_90", "attack_shots_per_90",
               "attack_shots_on_target_per_90", "attack_touches_box_per_90", "attack_successful_dribbles_per_90"],
    "Midfield": ["expected_goals_per_90", "expected_assists_per_90", "midfield_key_passes_per_90",
                 "midfield_through_balls_per_90", "midfield_passes_per_90", "midfield_recoveries_per_90",
                 "midfield_tackles_won_per_90", "midfield_ground_duels_won_per_90"],
    "Defender": ["defender_tackles_won_per_90", "defender_interceptions_per_90", "defender_clearances_per_90",
                 "defender_aerial_duels_won_per_90", "defender_ground_duels_won_per_90", "defender_passes_per_90",
                 "expected_assists_per_90"],
    "Goalkeeper": ["goalkeeper_saves_per_90", "goalkeeper_goals_prevented_per_90", "goalkeeper_clean_sheet_pct",
                   "goalkeeper_high_claims_per_90", "goalkeeper_long_ball_accuracy"],
}


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_forecasts() -> pd.DataFrame:
    df = pd.read_csv(APP_DATA / "forecasts.csv")
    df["age_band"] = pd.cut(df["age"], [0, 20, 23, 26, 30, 99], right=False, labels=AGE_BANDS)
    df["value_band"] = pd.cut(df["current_market_value_eur"], [0, 1e6, 5e6, 10e6, 25e6, 50e6, 1e13],
                              right=False, labels=VALUE_BANDS)
    df["log_ratio"] = np.log(df["actual_next_market_value_eur"] / df["predicted_next_market_value_eur"])
    df["beats_naive"] = df["abs_error"] < df["naive_abs_error"]
    return df


@st.cache_data(show_spinner=False)
def load_history() -> pd.DataFrame:
    h = pd.read_csv(APP_DATA / "valuation_history.csv", parse_dates=["date"])
    return h


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads((APP_DATA / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, ttl=3600)
def load_live():
    return pd.read_csv(APP_DATA / "live_players.csv")


@st.cache_data(show_spinner=False, ttl=3600)
def load_shirt_numbers() -> dict:
    """player_id -> squad number, from data/live/shirt_numbers.csv (official squad lists, matched by name)."""
    s = pd.read_csv(ROOT / "data" / "live" / "shirt_numbers.csv").dropna(subset=["player_id"])
    return dict(zip(s.player_id.astype(int), s.number.astype(int)))


@st.cache_data(show_spinner=False, ttl=3600)
def load_style():
    """Style fingerprints per player and season, the change between seasons, and the checks behind them."""
    profiles = pd.read_csv(APP_DATA / "style_profiles.csv")
    drift = pd.read_csv(APP_DATA / "style_drift.csv")
    metrics = json.loads((APP_DATA / "style_metrics.json").read_text(encoding="utf-8"))
    return profiles, drift, metrics


@st.cache_data(show_spinner=False, ttl=3600)
def load_live_percentiles():
    return pd.read_csv(APP_DATA / "live_percentiles.csv")


@st.cache_data(show_spinner=False, ttl=3600)
def load_live_metrics():
    return json.loads((APP_DATA / "live_metrics.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ season language
def season_label(season: int) -> str:
    return f"{season}/{str(season + 1)[-2:]}"


def target_label(season: int) -> str:
    """The forecast target: last valuation in the season after `season`."""
    return f"end of {season + 1}/{str(season + 2)[-2:]}"


def snapshot_date(season: int) -> pd.Timestamp:
    return pd.Timestamp(year=season + 1, month=7, day=31)


def target_date(season: int) -> pd.Timestamp:
    return pd.Timestamp(year=season + 2, month=7, day=31)


# ------------------------------------------------------------------ formatting
def eur(x: float, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    a = abs(x)
    if a >= 1e6:
        s = f"€{a / 1e6:.{digits}f}M"
    elif a >= 1e3:
        s = f"€{a / 1e3:.0f}K"
    else:
        s = f"€{a:,.0f}"
    return ("−" if x < 0 else "") + s


def pct(x: float, digits: int = 1, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:+.{digits}f}%" if signed else f"{x:.{digits}f}%"


# ------------------------------------------------------------------ theme
# Bundled so the pixel font loads even where Google Fonts is blocked (SIL Open Font License, see fonts/OFL.txt).
_FONT = base64.b64encode((Path(__file__).parent / "fonts" / "PressStart2P-Regular.ttf").read_bytes()).decode()
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');
@font-face {{ font-family: 'Press Start 2P'; src: url(data:font/ttf;base64,{_FONT}) format('truetype'); font-display: swap; }}
html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea, select, button {{
  font-family: 'Public Sans', system-ui, sans-serif;
}}
h1, h2, h3, h4, .tl-display {{ font-family: {PIXEL} !important; color: {INK}; letter-spacing: 0; }}
h1 {{ font-size: 1.55rem !important; line-height: 1.55 !important; color: {GOLD} !important;
      text-shadow: 3px 3px 0 #000; font-weight: 400 !important; }}
h2, h3 {{ font-size: 0.95rem !important; line-height: 1.6 !important; font-weight: 400 !important; margin-top: 1.2rem; }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
[data-testid="stSidebarNavLink"] p {{ font-family: {PIXEL}; font-size: 0.6rem; line-height: 1.7; }}
[data-testid="stMetricValue"] {{ font-family: {PIXEL}; font-size: 1.2rem; color: {GOLD}; }}
[data-testid="stMetricLabel"] p {{ color: {INK_2}; font-size: 0.86rem; }}
.tl-sub {{ color: {INK_2}; font-size: 1.02rem; max-width: 72ch; margin-top: -0.2rem; }}
.tl-muted {{ color: {MUTED}; font-size: 0.86rem; }}
.tl-muted a, .tl-sub a {{ color: {FORECAST}; }}
.tl-hero-label {{ color: {INK_2}; font-size: 0.95rem; margin-bottom: 0.1rem; }}
.tl-hero-number {{ font-family: {PIXEL}; font-size: 2.4rem; line-height: 1.3; color: {FORECAST}; margin: 0.3rem 0; }}
.tl-hero-range {{ font-weight: 600; font-size: 1.1rem; color: {INK}; font-variant-numeric: tabular-nums; }}
.tl-chip {{ display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.18rem 0.6rem;
  font-size: 0.84rem; font-weight: 600; border: 2px solid {GRID}; background: {SURFACE}; color: {INK}; }}
.tl-chip .dot {{ width: 0.55rem; height: 0.55rem; display: inline-block; }}
.tl-note {{ border: 3px solid {GOLD}; padding: 0.6rem 0.9rem; background: {SURFACE}; color: {INK_2};
  font-size: 0.95rem; line-height: 1.55; box-shadow: 4px 4px 0 #000; }}
.tl-step {{ display: grid; grid-template-columns: 2.2rem 1fr; gap: 0.6rem; margin-bottom: 0.9rem; }}
.tl-step .n {{ font-family: {PIXEL}; font-size: 1.1rem; color: {FORECAST}; line-height: 1.4; }}
.tl-step .t {{ font-weight: 600; color: {INK}; }}
.tl-step .d {{ color: {INK_2}; font-size: 0.92rem; }}
/* pixel panels */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], .px-panel {{
  border: 4px solid {INK}; background: {SURFACE}; box-shadow: 6px 6px 0 #000; padding: 6px; }}
.stMarkdown table {{ border: 4px solid {INK}; box-shadow: 6px 6px 0 #000; }}
/* player card */
.px-card {{ display: grid; grid-template-columns: auto 1fr; gap: 1.6rem; align-items: start; }}
.px-pitch {{ background: repeating-linear-gradient(#2E8B4A 0 14px, #277A40 14px 28px); border: 4px solid {INK};
  box-shadow: 6px 6px 0 #000; padding: 18px 22px 10px; text-align: center; }}
.px-pitch svg {{ display: block; margin: 0 auto; }}
.px-plate {{ margin-top: 10px; background: #000; color: {INK}; font-family: {PIXEL}; font-size: 0.6rem;
  padding: 6px 8px; letter-spacing: 0.05em; }}
.px-name {{ font-family: {PIXEL}; font-size: 1.25rem; line-height: 1.5; color: {INK}; text-shadow: 3px 3px 0 #000; }}
.px-meta {{ color: {INK_2}; margin: 0.35rem 0 0.6rem; }}
.px-badge {{ display: inline-block; font-family: {PIXEL}; font-size: 0.58rem; padding: 6px 8px; margin-right: 6px;
  border: 2px solid #000; box-shadow: 3px 3px 0 #000; color: #000; }}
.px-meters {{ margin-top: 1rem; display: grid; grid-template-columns: 11.5rem 1fr 6rem; gap: 0.55rem 0.9rem;
  align-items: center; }}
.px-label {{ font-family: {PIXEL}; font-size: 0.56rem; line-height: 1.5; color: {INK_2}; }}
.px-bar {{ height: 18px; background: #000; border: 2px solid {INK}; position: relative; }}
.px-bar span {{ position: absolute; inset: 2px auto 2px 2px;
  background-image: repeating-linear-gradient(90deg, var(--c) 0 10px, transparent 10px 12px); }}
.px-value {{ font-weight: 700; font-size: 1.05rem; color: {INK}; font-variant-numeric: tabular-nums; text-align: right; }}
.px-small {{ color: {MUTED}; font-size: 0.8rem; }}
@media (max-width: 760px) {{
  .px-card {{ grid-template-columns: 1fr; }}
  .px-meters {{ grid-template-columns: 7.5rem 1fr 4.5rem; }}
  h1 {{ font-size: 1.05rem !important; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    tmpl = go.layout.Template()
    tmpl.layout = go.Layout(
        font=dict(family="Public Sans, system-ui, sans-serif", size=13, color=INK_2),
        title=dict(font=dict(family="Press Start 2P, monospace", size=12, color=INK)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[FORECAST, ACTUAL, GOLD, NAIVE],
        xaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", tickfont=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#000000", bordercolor=INK, font=dict(color=INK, family="Public Sans")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK_2)),
        margin=dict(l=10, r=10, t=40, b=10),
        bargap=0.28, bargroupgap=0.08,
    )
    pio.templates["transferlab"] = tmpl
    pio.templates.default = "transferlab"


def chip(text: str, color: str) -> str:
    return f'<span class="tl-chip"><span class="dot" style="background:{color}"></span>{text}</span>'


PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}
