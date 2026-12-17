"""Home page: which players' prices do their stats explain?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from transferlab_app.core import ACTUAL, FORECAST, INK_2, MUTED, NAIVE, PLOT_CONFIG, eur, load_live, load_live_metrics, pct
from transferlab_app.views.live import day

MIN_MINUTES, MIN_VALUE, GAP = 450, 10e6, 0.25
ABOVE, BELOW, CLOSE = "Stats say more", "Market says more", "About right"
COLORS = {ABOVE: FORECAST, BELOW: ACTUAL, CLOSE: NAIVE}
TICKS = dict(tickvals=[1e7, 2e7, 5e7, 1e8, 2e8], ticktext=["€10M", "€20M", "€50M", "€100M", "€200M"])


def load() -> pd.DataFrame:
    d = load_live()
    d = d[(d.minutes >= MIN_MINUTES) & (d.tm_value >= MIN_VALUE)].copy()
    d["gap"] = d.price_stats - d.tm_value
    d["gap_pct"] = d.price_stats / d.tm_value - 1
    d["verdict"] = CLOSE
    d.loc[d.gap_pct >= GAP, "verdict"] = ABOVE
    d.loc[d.gap_pct <= -GAP, "verdict"] = BELOW
    return d


def map_chart(d: pd.DataFrame, named: pd.DataFrame) -> go.Figure:
    low, high = 5e6, max(d.tm_value.max(), d.price_stats.max()) * 1.25
    fig = go.Figure(go.Scatter(x=[low, high], y=[low, high], mode="lines", hoverinfo="skip", showlegend=False,
                               line=dict(color=MUTED, width=1.5, dash="dash")))
    for verdict in (CLOSE, ABOVE, BELOW):
        q = d[d.verdict == verdict]
        fig.add_trace(go.Scatter(
            x=q.tm_value, y=q.price_stats, mode="markers", name=verdict,
            marker=dict(size=10, color=COLORS[verdict], opacity=0.75, line=dict(width=1, color="white")),
            customdata=list(zip(q.name, q.team, q.tm_value.map(eur), q.price_stats.map(eur))),
            hovertemplate="<b>%{customdata[0]}</b>, %{customdata[1]}<br>Market %{customdata[2]}"
                          "<br>Stats %{customdata[3]}<extra></extra>"))
    for r in named.itertuples():
        # Plotly places annotations on a log axis by the logarithm of the value.
        fig.add_annotation(x=np.log10(r.tm_value), y=np.log10(r.price_stats), text=r.name, showarrow=False,
                           yshift=13 if r.verdict != BELOW else -13, font=dict(size=11, color=INK_2))
    fig.update_layout(height=560, legend=dict(y=1.02), margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(type="log", title="Market value (Transfermarkt)", range=[6.96, 8.42], **TICKS),
                      yaxis=dict(type="log", title="What his stats say", range=[6.7, 8.35], **TICKS))
    return fig


def ranking(d: pd.DataFrame, color: str) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=d.gap.abs(), y=d.name, orientation="h", marker=dict(color=color, cornerradius=4), hoverinfo="skip",
        text=[f"{eur(g, 0) if g < 0 else '+' + eur(g, 0)}  (stats {eur(s, 0)}, market {eur(t, 0)})"
              for g, s, t in zip(d.gap, d.price_stats, d.tm_value)],
        textposition="outside", textfont=dict(color=INK_2, size=12), cliponaxis=False))
    fig.update_layout(height=370, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False, range=[0, d.gap.abs().max() * 3.0]),
                      yaxis=dict(autorange="reversed", showgrid=False))
    return fig


def record(m: dict) -> None:
    st.markdown("### Do the gaps come true?")
    saved = m["saved_lists"]
    lists = "1 list" if saved["count"] == 1 else f'{saved["count"]} weekly lists'
    if not m["track_record"]:
        st.markdown(f'<div class="tl-note">Not known yet. These gaps are saved every week ({lists} so far, the first on '
                    f'{day(saved["first"])}) and will be checked automatically when Transfermarkt next updates Premier '
                    'League values. Saved lists are never changed afterwards.</div>', unsafe_allow_html=True)
        return
    st.markdown(f'<p class="tl-muted">Each list was saved before the Transfermarkt update it is checked against. {lists} '
                f'saved since {day(saved["first"])}.</p>', unsafe_allow_html=True)
    names = {"stats_above": ABOVE, "in_line": CLOSE, "stats_below": BELOW}
    rows = [{"Saved": day(r["saved_on"]), "Checked": day(r["update_date"]), "Group": names[g], "Players": v["players"],
             "Value rose": pct(v["rose_pct"], 0), "Value fell": pct(v["fell_pct"], 0),
             "Average change": pct(v["average_change_pct"], 0, True)}
            for r in reversed(m["track_record"]) for g, v in r["groups"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render() -> None:
    d, m = load(), load_live_metrics()
    st.title("Which Premier League players are worth their price tag?")
    st.markdown('<p class="tl-sub">Each player is priced from his performances alone, then compared with the market. '
                'The gap is what his stats cannot explain: reputation, potential, or something the model misses.</p>',
                unsafe_allow_html=True)
    above, below = d.sort_values("gap", ascending=False).head(8), d.sort_values("gap").head(8)
    st.plotly_chart(map_chart(d, pd.concat([above.head(5), below.head(4)])), width="stretch", config=PLOT_CONFIG)
    st.markdown(f'<p class="tl-muted">{len(d)} players with {MIN_MINUTES}+ league minutes and a market value of €10M or '
                'more. On the dashed line, both prices agree. Hover for names.</p>', unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("### Stats say more")
        st.markdown('<p class="tl-muted">Possible bargains, or a catch the stats do not show.</p>', unsafe_allow_html=True)
        st.plotly_chart(ranking(above, FORECAST), width="stretch", config=PLOT_CONFIG)
    with b:
        st.markdown("### Market says more")
        st.markdown('<p class="tl-muted">The market pays extra for something beyond his stats.</p>', unsafe_allow_html=True)
        st.plotly_chart(ranking(below, ACTUAL), width="stretch", config=PLOT_CONFIG)
    record(m)
    s, z = m["test_stats_only"], m["test_stats_only_stars"]
    st.markdown(f'<p class="tl-muted" style="margin-top:1rem">A gap is a question, not a verdict. The stats price typically '
                f'misses by {s["median_miss_pct"]:.0f}%, and players worth €60M or more come out at about '
                f'{z["share_of_real_value_pct"]:.0f}% of their market value on average, so part of every star\'s gap is the '
                'model. Transfermarkt values are estimates, not asking prices.</p>', unsafe_allow_html=True)
