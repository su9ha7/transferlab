"""Model performance: rolling validation and the locked 2024 test."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from transferlab_app.core import (ACTUAL, BAND_80, FORECAST, GRID, INK, INK_2, MUTED, NAIVE, PLOT_CONFIG, eur,
                                  load_forecasts, load_metrics, pct, season_label)


def mae_by_season(m: dict) -> go.Figure:
    seasons = ["2021", "2022", "2023", "2024"]
    x = [f"{season_label(int(s))}<br>{'final test' if s == '2024' else 'validation'}" for s in seasons]
    model = [m["seasons"][s]["mae"] for s in seasons]
    naive = [m["seasons"][s]["naive_mae"] for s in seasons]
    imp = [m["seasons"][s]["improvement_pct"] for s in seasons]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=naive, name="Naive baseline (next = current)", marker=dict(color=NAIVE, cornerradius=4),
                         hovertemplate="Naive MAE: €%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Bar(x=x, y=model, name="Random Forest", marker=dict(color=FORECAST, cornerradius=4),
                         text=[f"{i:.1f}% better" for i in imp], textposition="outside",
                         textfont=dict(color=INK, size=12), cliponaxis=False,
                         hovertemplate="Model MAE: €%{y:,.0f}<extra></extra>"))
    fig.add_vrect(x0=2.5, x1=3.5, fillcolor="#EEF4FC", line_width=0, layer="below")
    fig.update_layout(barmode="group", height=380, yaxis=dict(tickprefix="€", tickformat="~s", title=None),
                      title=dict(text="Mean absolute error by season", x=0, y=0.98), legend=dict(y=1.0),
                      margin=dict(t=70))
    return fig


LOG_TICKS = dict(tickvals=[1e5, 1e6, 1e7, 1e8], ticktext=["€100K", "€1M", "€10M", "€100M"])


def pred_vs_actual(df) -> go.Figure:
    lo, hi = 1e5, df[["actual_next_market_value_eur", "predicted_next_market_value_eur"]].max().max() * 1.3
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect forecast",
                             line=dict(color=MUTED, width=1.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=df.predicted_next_market_value_eur, y=df.actual_next_market_value_eur, mode="markers",
        name="Player (2024 test)", marker=dict(size=9, color=FORECAST, opacity=0.75, line=dict(width=1, color="white")),
        customdata=np.stack([df.player_name, df.current_market_value_eur], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>Forecast €%{x:,.0f}<br>Actual €%{y:,.0f}"
                      "<br>Current €%{customdata[1]:,.0f}<extra></extra>"))
    fig.update_layout(height=420, showlegend=False,
                      title=dict(text="Forecast vs actual, 2024 test (log scale)", x=0, y=0.98),
                      xaxis=dict(type="log", title="Forecast", range=[5, np.log10(hi)], **LOG_TICKS),
                      yaxis=dict(type="log", title="Actual", range=[5, np.log10(hi)], **LOG_TICKS))
    fig.add_annotation(x=np.log10(hi / 4), y=np.log10(3e5), xref="x", yref="y", text="forecast too high ↘",
                       showarrow=False, font=dict(color=MUTED, size=12))
    fig.add_annotation(x=np.log10(5e5), y=np.log10(hi / 4), xref="x", yref="y", text="↖ forecast too low",
                       showarrow=False, font=dict(color=MUTED, size=12))
    return fig


def coverage_chart(ft: dict) -> go.Figure:
    rows = [("80% absolute range", 80, ft["coverage_absolute_80_pct"]),
            ("80% value-scaled range", 80, ft["coverage_relative_80_pct"]),
            ("90% absolute range", 90, ft["coverage_absolute_90_pct"]),
            ("90% value-scaled range", 90, ft["coverage_relative_90_pct"])]
    fig = go.Figure()
    for i, (name, target, got) in enumerate(rows):
        fig.add_trace(go.Scatter(x=[target, got], y=[name, name], mode="lines", line=dict(color=GRID, width=3),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[r[1] for r in rows], y=[r[0] for r in rows], mode="markers", name="Target",
                             marker=dict(symbol="line-ns", size=22, line=dict(width=3, color=INK)),
                             hovertemplate="Target %{x}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r[2] for r in rows], y=[r[0] for r in rows], mode="markers+text", name="Observed in 2024",
                             marker=dict(size=14, color=FORECAST, line=dict(width=2, color="white")),
                             text=[f"{r[2]:.1f}%" for r in rows], textposition="middle left",
                             textfont=dict(color=INK, size=12),
                             hovertemplate="Observed %{x:.1f}%<extra></extra>"))
    fig.update_layout(height=280, title=dict(text="Empirical range coverage on the 2024 test", x=0, y=0.98),
                      xaxis=dict(range=[60, 95], ticksuffix="%"), yaxis=dict(autorange="reversed", showgrid=False),
                      legend=dict(y=1.08), margin=dict(t=70))
    return fig


def render() -> None:
    m = load_metrics()
    fc = load_forecasts()
    ft = m["final_test"]
    vp = m["validation_pooled"]
    st.title("Model performance")
    st.markdown('<p class="tl-sub">Every number here is out-of-sample. Seasons 2021 to 2023 were forecast in '
                'rolling validation (each fold trained only on earlier seasons). Season 2024 is the locked final '
                'test: trained on 2020 to 2023, evaluated once.</p>', unsafe_allow_html=True)

    st.markdown("### Final test: 2024")
    k = st.columns(5)
    k[0].metric("MAE", eur(ft["mae_eur"], 2))
    k[1].metric("Naive MAE", eur(ft["naive_mae_eur"], 2))
    k[2].metric("Improvement vs naive", pct(ft["mae_improvement_pct"]))
    k[3].metric("RMSE", eur(ft["rmse_eur"], 2), f"{pct(ft['rmse_improvement_pct'])} better than naive",
                delta_color="off")
    k[4].metric("Players forecast", f"{int(ft['predictions'])}",
                f"{ft['share_rows_model_beats_naive_pct']:.0f}% beat naive", delta_color="off")
    st.markdown("### Rolling validation: 2021 to 2023")
    v = st.columns(5)
    v[0].metric("MAE", eur(vp["mae"], 2))
    v[1].metric("Naive MAE", eur(vp["naive_mae"], 2))
    v[2].metric("Improvement vs naive", pct(vp["improvement_pct"]))
    v[3].metric("RMSE", eur(vp["rmse"], 2))
    v[4].metric("Forecasts", f"{vp['rows']}")

    st.plotly_chart(mae_by_season(m), width="stretch", config=PLOT_CONFIG)
    st.markdown('<div class="tl-note">The improvement swings from 5% to 18% between seasons, so a single number '
                'overstates the precision. 2024 was a hard year for the naive baseline. A fair summary is that the '
                'model cuts error by roughly 12 to 18% compared with assuming no change. An earlier 46-feature model '
                'had also been scored on 2024 before the final feature set was chosen, so this is a held-out but not '
                'pristine test (see Methodology).</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        st.plotly_chart(pred_vs_actual(fc[fc.season == 2024]), width="stretch", config=PLOT_CONFIG)
    with c2:
        st.plotly_chart(coverage_chart(ft), width="stretch", config=PLOT_CONFIG)
        st.markdown('<p class="tl-muted">Ranges were calibrated on the 2021 to 2023 forecast errors and applied '
                    'unchanged to 2024. The dashboard shows the value-scaled range, which widens with player '
                    'value. Coverage is close to target overall but uneven: see Error analysis.</p>',
                    unsafe_allow_html=True)

    st.markdown("### How it works")
    steps = [
        ("Historical football data", "Premier League player-seasons 2020 to 2024: Transfermarkt valuations, "
         "lineups and transfers, plus per-90 match statistics."),
        ("Feature engineering", "60 features: value, age and minutes; position (taken from that season's lineups); "
         "position-specific per-90 stats; and Transfermarkt valuation history up to the forecast date."),
        ("Temporal validation", "Each forecast season is predicted by a model trained only on earlier seasons. "
         "2024 was held back as a final test."),
        ("Random Forest prediction", "The model predicts the log change in value; the forecast is current value "
         "times the predicted change."),
        ("Empirical forecast range", "Bands come from the spread of past forecast errors, not from a statistical "
         "model of uncertainty, and are checked against the held-out season."),
    ]
    cols = st.columns(len(steps))
    for i, (col, (t, d)) in enumerate(zip(cols, steps), start=1):
        col.markdown(f'<div class="tl-step"><div class="n">{i}</div><div><div class="t">{t}</div>'
                     f'<div class="d">{d}</div></div></div>', unsafe_allow_html=True)
