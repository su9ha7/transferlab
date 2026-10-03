"""Error analysis: where the model works, where it struggles, and how reliable the ranges are."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from transferlab_app.core import (ACTUAL, AGE_BANDS, BAND_80, FORECAST, GRID, INK, INK_2, MUTED, NAIVE,
                                  PLOT_CONFIG, POSITIONS, VALUE_BANDS, eur, load_forecasts, pct, season_label)


def segment_bars(df: pd.DataFrame, by: str, order: list, title: str) -> go.Figure:
    g = df.groupby(by, observed=True).agg(n=("abs_error", "size"), mae=("abs_error", "mean"),
                                          naive=("naive_abs_error", "mean")).reindex(order).dropna()
    imp = (1 - g.mae / g.naive) * 100
    x = [f"{k}<br><span style='color:{MUTED}'>n={int(n)}</span>" for k, n in zip(g.index, g.n)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=g.naive, name="Naive baseline", marker=dict(color=NAIVE, cornerradius=4),
                         hovertemplate="Naive MAE €%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Bar(x=x, y=g.mae, name="Random Forest", marker=dict(color=FORECAST, cornerradius=4),
                         text=[("▲ " if i >= 0 else "▼ ") + f"{i:+.0f}%" for i in imp], textposition="outside",
                         textfont=dict(color=INK, size=12), cliponaxis=False,
                         hovertemplate="Model MAE €%{y:,.0f}<extra></extra>"))
    fig.update_layout(barmode="group", height=360, title=dict(text=title, x=0, y=0.98), legend=dict(y=1.0),
                      yaxis=dict(tickprefix="€", tickformat="~s"), margin=dict(t=70))
    return fig


def coverage_by(df: pd.DataFrame, by: str, order: list, title: str) -> go.Figure:
    g = df.groupby(by, observed=True).agg(n=("in_range80", "size"), c80=("in_range80", "mean"),
                                          c90=("in_range90", "mean")).reindex(order).dropna()
    x = [f"{k}<br><span style='color:{MUTED}'>n={int(n)}</span>" for k, n in zip(g.index, g.n)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=g.c80 * 100, name="Inside 80% range", marker=dict(color=BAND_80, cornerradius=4),
                         text=[f"{v:.0f}%" for v in g.c80 * 100], textposition="outside", cliponaxis=False,
                         textfont=dict(color=INK, size=12),
                         hovertemplate="Inside 80% range: %{y:.0f}%<extra></extra>"))
    fig.add_hline(y=80, line=dict(color=INK, width=1.5, dash="dash"))
    fig.add_annotation(x=0, xref="paper", y=80, text="80% target", showarrow=False, yshift=10,
                       xanchor="left", font=dict(color=INK_2, size=12), bgcolor="rgba(246,247,249,0.85)")
    fig.update_layout(height=340, showlegend=False, title=dict(text=title, x=0, y=0.98),
                      yaxis=dict(range=[0, 108], ticksuffix="%"), margin=dict(t=50))
    return fig


def error_distribution(df: pd.DataFrame) -> go.Figure:
    ratio = np.clip(df["log_ratio"], np.log(0.2), np.log(5))
    fig = go.Figure(go.Histogram(x=ratio, nbinsx=40, marker=dict(color=FORECAST, line=dict(color="white", width=1)),
                                 hovertemplate="%{y} players<extra></extra>"))
    ticks = [0.25, 0.5, 0.67, 1, 1.5, 2, 4]
    fig.add_vline(x=0, line=dict(color=INK, width=1.5))
    fig.update_layout(height=340, showlegend=False, bargap=0.02,
                      title=dict(text="Actual value ÷ forecast", x=0, y=0.98),
                      xaxis=dict(tickvals=np.log(ticks), ticktext=[f"{t:g}×" for t in ticks], title=None),
                      yaxis=dict(title="Players"), margin=dict(t=50))
    fig.add_annotation(x=np.log(0.33), y=1, yref="paper", text="forecast too high", showarrow=False,
                       font=dict(color=MUTED, size=12))
    fig.add_annotation(x=np.log(3), y=1, yref="paper", text="forecast too low", showarrow=False,
                       font=dict(color=MUTED, size=12))
    return fig


def render() -> None:
    fc = load_forecasts()
    st.title("Error analysis")
    st.markdown('<p class="tl-sub">The model is not equally good for every player. It is strongest where value '
                'follows predictable age and form patterns, and weakest for young players who break out and for '
                'stars whose valuations are re-rated by events the statistics do not see.</p>',
                unsafe_allow_html=True)

    choice = st.segmented_control("Forecasts", ["Final test (2024)", "Rolling validation (2021-23)", "All seasons"],
                                  default="Final test (2024)")
    df = {"Final test (2024)": fc[fc.season == 2024],
          "Rolling validation (2021-23)": fc[fc.season < 2024]}.get(choice, fc)
    if choice == "Rolling validation (2021-23)" or choice == "All seasons":
        st.markdown('<div class="tl-note">For 2021 to 2023 the ranges were calibrated on these same forecasts, so '
                    'their coverage is in-sample. Only the 2024 coverage is an independent check.</div>',
                    unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.plotly_chart(segment_bars(df, "age_band", AGE_BANDS, "Error by age"), width="stretch",
                        config=PLOT_CONFIG)
    with c2:
        st.plotly_chart(segment_bars(df, "value_band", VALUE_BANDS, "Error by current market value"),
                        width="stretch", config=PLOT_CONFIG)
    st.markdown('<p class="tl-muted">▲ marks segments where the model beats the naive baseline, ▼ where it does '
                'worse. Errors are in euros, so expensive players dominate the totals.</p>', unsafe_allow_html=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.plotly_chart(segment_bars(df, "position", POSITIONS, "Error by position (season-specific)"),
                        width="stretch", config=PLOT_CONFIG)
    with c4:
        st.plotly_chart(error_distribution(df), width="stretch", config=PLOT_CONFIG)

    st.markdown("### How reliable are the ranges?")
    c5, c6 = st.columns(2, gap="large")
    with c5:
        st.plotly_chart(coverage_by(df, "age_band", AGE_BANDS, "Share inside the 80% range, by age"),
                        width="stretch", config=PLOT_CONFIG)
    with c6:
        st.plotly_chart(coverage_by(df, "value_band", VALUE_BANDS, "Share inside the 80% range, by value"),
                        width="stretch", config=PLOT_CONFIG)

    st.markdown("### Largest misses")
    top = df.sort_values("abs_error", ascending=False).head(15)
    table = pd.DataFrame({
        "Player": top.player_name,
        "Season": top.season.map(season_label),
        "Age": top.age.round(0).astype("Int64"),
        "Position": top.position,
        "Current": top.current_market_value_eur.map(eur),
        "Forecast": top.predicted_next_market_value_eur.map(eur),
        "Actual": top.actual_next_market_value_eur.map(eur),
        "Error": top.abs_error.map(eur),
        "Inside 80% range": np.where(top.in_range80, "✓ yes", "✗ no"),
    })
    st.dataframe(table, hide_index=True, width="stretch")
