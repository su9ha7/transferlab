"""Player forecast page: the forecast, its empirical range, and what actually happened."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from transferlab_app.core import (ACTUAL, BAND_80, BAND_90, CRITICAL, FORECAST, GOOD, GRID, INK, INK_2, MUTED,
                                  NAIVE, PLOT_CONFIG, POSITION_STATS, STAT_LABELS, chip, eur, load_forecasts,
                                  load_history, pct, season_label, snapshot_date, target_date, target_label)

POSITION_NOUN = {"Attack": "Attacker", "Midfield": "Midfielder", "Defender": "Defender", "Goalkeeper": "Goalkeeper"}


def range_ruler(r: pd.Series) -> go.Figure:
    cur, pred, act = r.current_market_value_eur, r.predicted_next_market_value_eur, r.actual_next_market_value_eur
    lo80, hi80, lo90, hi90 = r.range80_low, r.range80_high, r.range90_low, r.range90_high
    xmin = min(lo90, cur, act)
    xmax = max(hi90, cur, act)
    pad = (xmax - xmin) * 0.06
    fig = go.Figure()
    fig.add_shape(type="rect", x0=lo90, x1=hi90, y0=-0.42, y1=0.42, fillcolor=BAND_90, line_width=0, layer="below")
    fig.add_shape(type="rect", x0=lo80, x1=hi80, y0=-0.42, y1=0.42, fillcolor=BAND_80, line_width=0, layer="below")
    pts = [
        ("Current value", cur, "line-ns", 30, INK, dict(width=3, color=INK)),
        ("Forecast", pred, "circle", 20, FORECAST, dict(width=2, color="white")),
        ("Actual outcome", act, "diamond", 18, ACTUAL, dict(width=2, color="white")),
    ]
    for name, x, sym, size, color, line in pts:
        fig.add_trace(go.Scatter(x=[x], y=[0], mode="markers", name=name,
                                 marker=dict(symbol=sym, size=size, color=color, line=line),
                                 hovertemplate=f"{name}: {eur(x, 2)}<extra></extra>"))
    # direct labels: forecast above, the other two below; stagger if close
    span = xmax - xmin + 2 * pad
    close = abs(cur - act) < span * 0.16
    labels = [("Forecast " + eur(pred), pred, 0.95, FORECAST),
              ("Now " + eur(cur), cur, -0.95, INK),
              ("Actual " + eur(act), act, -0.95 if not close else -1.55, ACTUAL)]
    for text, x, y, color in labels:
        fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>", showarrow=False, font=dict(color=color, size=13))
    for text, x in [(f"80% range {eur(lo80)}–{eur(hi80)}", (lo80 + hi80) / 2)]:
        fig.add_annotation(x=x, y=1.55, text=text, showarrow=False, font=dict(color=INK_2, size=12))
    fig.update_layout(height=200, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(range=[xmin - pad, xmax + pad], showgrid=False, tickformat="~s",
                                 tickprefix="€", tickfont=dict(color=MUTED)),
                      yaxis=dict(range=[-1.9, 1.9], visible=False))
    return fig


def trajectory(r: pd.Series, hist: pd.DataFrame) -> go.Figure:
    snap, tgt = snapshot_date(r.season), target_date(r.season)
    h = hist[hist.player_id == r.player_id].sort_values("date")
    before, after = h[h.date <= snap], h[h.date >= snap]
    fig = go.Figure()
    if len(before):
        fig.add_trace(go.Scatter(x=before.date, y=before.value_eur, mode="lines+markers", line_shape="hv",
                                 name="Market value (known at forecast time)",
                                 line=dict(color=INK_2, width=2), marker=dict(size=6, color=INK_2),
                                 hovertemplate="%{x|%d %b %Y}: €%{y:,.0f}<extra></extra>"))
    if len(after):
        bridge = pd.concat([before.tail(1), after])
        fig.add_trace(go.Scatter(x=bridge.date, y=bridge.value_eur, mode="lines+markers", line_shape="hv",
                                 name="What happened afterwards",
                                 line=dict(color=MUTED, width=2, dash="dot"), marker=dict(size=5, color=MUTED),
                                 hovertemplate="%{x|%d %b %Y}: €%{y:,.0f}<extra></extra>"))
    # range at the target date
    fig.add_trace(go.Scatter(x=[tgt, tgt], y=[r.range90_low, r.range90_high], mode="lines", name="90% range",
                             line=dict(color=BAND_90, width=14), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[tgt, tgt], y=[r.range80_low, r.range80_high], mode="lines", name="80% range",
                             line=dict(color=BAND_80, width=14), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[tgt], y=[r.predicted_next_market_value_eur], mode="markers", name="Forecast",
                             marker=dict(size=16, color=FORECAST, line=dict(width=2, color="white")),
                             hovertemplate="Forecast: €%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[tgt], y=[r.actual_next_market_value_eur], mode="markers", name="Actual outcome",
                             marker=dict(size=15, symbol="diamond", color=ACTUAL, line=dict(width=2, color="white")),
                             hovertemplate="Actual: €%{y:,.0f}<extra></extra>"))
    fig.add_vline(x=snap, line=dict(color=GRID, width=2, dash="dash"))
    fig.add_annotation(x=snap, y=1.04, yref="paper", text="Forecast made", showarrow=False,
                       font=dict(color=MUTED, size=12))
    start = max(pd.Timestamp(year=r.season - 3, month=7, day=1), h.date.min() if len(h) else snap)
    fig.update_layout(height=360, hovermode="closest",
                      xaxis=dict(range=[start, tgt + pd.Timedelta(days=160)], showgrid=False),
                      yaxis=dict(tickprefix="€", tickformat="~s", rangemode="tozero"),
                      legend=dict(y=1.12))
    return fig


def stat_bars(r: pd.Series) -> go.Figure | None:
    cols = [c for c in POSITION_STATS[r.position] if not pd.isna(r.get(c + "__pct"))]
    if not cols:
        return None
    pcts = [r[c + "__pct"] * 100 for c in cols]
    vals = [r[c] for c in cols]
    labels = [STAT_LABELS[c] for c in cols]
    fig = go.Figure(go.Bar(
        x=pcts, y=labels, orientation="h", marker=dict(color="#5B6B86", cornerradius=4),
        text=[f"{p:.0f}th pct · {v:.2f}" for p, v in zip(pcts, vals)], textposition="outside",
        textfont=dict(color=INK_2, size=12), cliponaxis=False,
        hovertemplate="%{y}: %{x:.0f}th percentile<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=GRID, width=2, dash="dot"))
    fig.update_layout(height=46 * len(cols) + 60, showlegend=False,
                      xaxis=dict(range=[0, 130], tickvals=[0, 25, 50, 75, 100], ticksuffix="", title=None),
                      yaxis=dict(autorange="reversed", showgrid=False), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def render() -> None:
    fc = load_forecasts()
    hist = load_history()

    st.title("TransferLab")
    st.markdown('<p class="tl-sub">Forecasting a Premier League player\'s next-season market value from '
                'performance, position and market history. Every forecast here was made out-of-sample, '
                'so you can see it next to what actually happened.</p>', unsafe_allow_html=True)

    c1, c2 = st.columns([1, 2.2])
    with c1:
        seasons = sorted(fc.season.unique())
        season = st.selectbox("Forecast made after season", seasons, index=len(seasons) - 1,
                              format_func=lambda s: f"{season_label(s)}" + ("  (final test)" if s == 2024 else ""))
    pool = fc[fc.season == season].sort_values("current_market_value_eur", ascending=False)
    names = pool.player_name.tolist()
    default = names.index("Bukayo Saka") if "Bukayo Saka" in names else 0
    with c2:
        player = st.selectbox("Player", names, index=default,
                              help="Sorted by market value at the time of the forecast.")
    r = pool[pool.player_name == player].iloc[0]

    st.markdown(f"## {player}")
    mins = "–" if pd.isna(r.minutes_played) else f"{r.minutes_played:,.0f}"
    st.markdown(f'<p class="tl-sub">{POSITION_NOUN[r.position]}, aged {r.age:.0f}, {mins} league minutes '
                f'in {season_label(season)}</p>', unsafe_allow_html=True)

    # ---------------- hero: the forecast and its range
    change = (r.predicted_next_market_value_eur / r.current_market_value_eur - 1) * 100
    calib_chip = (chip("Range tested out-of-sample", FORECAST) if r.split == "Final test"
                  else chip("Range calibrated on these seasons (in-sample)", NAIVE))
    h1, h2 = st.columns([1, 1.7], gap="large")
    with h1:
        st.markdown(f'<div class="tl-hero-label">Forecast value at the {target_label(season)}</div>'
                    f'<div class="tl-hero-number">{eur(r.predicted_next_market_value_eur)}</div>'
                    f'<div class="tl-hero-range">80% empirical range: {eur(r.range80_low)} to {eur(r.range80_high)}</div>'
                    f'<div class="tl-muted" style="margin:0.5rem 0 0.8rem">90% empirical range: {eur(r.range90_low)} to {eur(r.range90_high)}. '
                    f'Expected change from {eur(r.current_market_value_eur)}: <b>{pct(change, 0, True)}</b>.</div>'
                    f'{calib_chip}', unsafe_allow_html=True)
    with h2:
        st.plotly_chart(range_ruler(r), width="stretch", config=PLOT_CONFIG)
        st.markdown('<p class="tl-muted">The forecast is an estimate. The shaded bands are built from how far '
                    'earlier forecasts missed. In the held-out 2024 test, 78% of actual outcomes fell inside the '
                    'darker 80% band and 90% inside the lighter 90% band. They are empirical forecast ranges, '
                    'not confidence intervals, and coverage is weaker for young and low-value players.</p>',
                    unsafe_allow_html=True)

    # ---------------- outcome
    st.markdown("### What actually happened")
    beat = r.abs_error < r.naive_abs_error
    inside = bool(r.in_range80)
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Actual value", eur(r.actual_next_market_value_eur),
              pct((r.actual_next_market_value_eur / r.current_market_value_eur - 1) * 100, 0, True) + " vs current",
              delta_color="off")
    o2.metric("Forecast error", eur(r.abs_error))
    o3.metric("Naive error (no change)", eur(r.naive_abs_error))
    with o4:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        st.markdown((chip("✓ Closer than naive", GOOD) if beat else chip("✗ Naive was closer", CRITICAL))
                    + "<br><br>"
                    + (chip("✓ Inside 80% range", GOOD) if inside else chip("✗ Outside 80% range", CRITICAL)),
                    unsafe_allow_html=True)

    st.plotly_chart(trajectory(r, hist), width="stretch", config=PLOT_CONFIG)

    # ---------------- player profile
    p1, p2 = st.columns([1.5, 1], gap="large")
    with p1:
        st.markdown("### Season profile")
        st.markdown(f'<p class="tl-muted">Per-90 statistics in {season_label(season)}, as a percentile among '
                    f'{POSITION_NOUN[r.position].lower()}s that season (50th = typical).</p>', unsafe_allow_html=True)
        if not pd.isna(r.minutes_played) and r.minutes_played < 450:
            st.markdown('<div class="tl-note">Fewer than 450 minutes played: per-90 numbers rest on a small '
                        'sample and can be extreme.</div>', unsafe_allow_html=True)
        fig = stat_bars(r)
        if fig is None:
            st.info("No per-90 statistics were matched for this player-season.")
        else:
            st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    with p2:
        st.markdown("### Market momentum")
        st.markdown('<p class="tl-muted">Transfermarkt valuation changes up to the forecast date.</p>',
                    unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Last 3 months", pct(r.tm_mv_change_3m_pct * 100, 0, True) if not pd.isna(r.tm_mv_change_3m_pct) else "–")
        m2.metric("Last 6 months", pct(r.tm_mv_change_6m_pct * 100, 0, True) if not pd.isna(r.tm_mv_change_6m_pct) else "–")
        m3, m4 = st.columns(2)
        m3.metric("Last 12 months", pct(r.tm_mv_change_12m_pct * 100, 0, True) if not pd.isna(r.tm_mv_change_12m_pct) else "–")
        ups = "–" if pd.isna(r.tm_up_revisions_12m) else f"{int(r.tm_up_revisions_12m)} / {int(r.tm_down_revisions_12m)}"
        m4.metric("Revisions (up / down)", ups, help="Transfermarkt value revisions in the 12 months before the forecast.")
        m5, m6 = st.columns(2)
        m5.metric("Appearances", "–" if pd.isna(r.appearances) else f"{int(r.appearances)}")
        m6.metric("Days since last revision", "–" if pd.isna(r.tm_days_since_update) else f"{int(r.tm_days_since_update)}")
