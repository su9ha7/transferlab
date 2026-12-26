"""Players now: today's price, the forecast, and where each player's numbers rank in Europe."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from transferlab_app.sprites import shirt_svg
from transferlab_app.core import (ACTUAL, GOLD, load_shirt_numbers, BAND_80, FORECAST, GRID, INK, INK_2, MUTED, NAIVE, PLOT_CONFIG, eur, load_live,
                                  load_live_metrics, load_live_percentiles, pct)

PLURAL = {"Goalkeeper": "goalkeepers", "Centre-back": "centre-backs", "Full-back": "full-backs",
          "Central midfielder": "central midfielders", "Striker": "strikers",
          "Winger or attacking midfielder": "wingers and attacking midfielders"}


def day(text: str) -> str:
    d = pd.Timestamp(text)
    return f"{d.day} {d:%B %Y}"


def ordinal(n: float) -> str:
    n = min(99, max(1, round(n)))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


STATUS = {"i": "Injured", "d": "Doubtful", "s": "Suspended", "n": "Not available"}


def availability(r: pd.Series) -> str:
    """One line on why he has missed games, and his status now."""
    played, total = r.games_played, r.games_played + r.games_out + r.games_unused + r.games_unclear
    parts = [f"Played in {played} of {total} games"]
    for n, text in [(r.games_out, "missed through injury, suspension or doubt"), (r.games_unused, "fit but not used"),
                    (r.games_unclear, "missed, reason not recorded")]:
        if n:
            parts.append(f"{n} {text}")
    line = ", ".join(parts) + "."
    if r.status in STATUS:
        line = f"<b>{STATUS[r.status]}</b>" + (f": {r.news}. " if pd.notna(r.news) else ". ") + line
    return line


BADGE = {"a": ("FIT", "#4CD964"), "i": ("INJURED", "#FF5C5C"), "d": ("DOUBTFUL", "#FFD23F"),
         "s": ("SUSPENDED", "#FF8A3D"), "n": ("UNAVAILABLE", "#8C8AA8")}


def meters(rows: list[tuple[str, float, str]], top: float) -> str:
    """Segmented 8-bit bars: (label, value, colour). Values are drawn against `top`."""
    out = []
    for label, value, colour in rows:
        width = 0 if pd.isna(value) else max(2, min(100, value / top * 100))
        out.append(f'<div class="px-label">{label}</div><div class="px-bar"><span style="--c:{colour};'
                   f'width:calc({width:.1f}% - 4px)"></span></div><div class="px-value">{eur(value) if top > 100 else value}</div>')
    return f'<div class="px-meters">{"".join(out)}</div>'


def player_card(r: pd.Series) -> str:
    number = load_shirt_numbers().get(int(r.player_id))
    sprite = shirt_svg(r.team, r.role, r["name"], number, 8)
    plate = f"#{number} · {r.team.upper()}" if number else r.team.upper()
    label, colour = BADGE.get(r.status, BADGE["a"])
    badges = f'<span class="px-badge" style="background:{colour}">{label}</span>'
    if r.games_unused:
        badges += f'<span class="px-badge" style="background:#8C8AA8">UNUSED SUB x{int(r.games_unused)}</span>'
    age = "" if pd.isna(r.age) else f" · aged {int(r.age)}"
    prices = [("PREDICTED TODAY", r.price_now, FORECAST), ("TRANSFERMARKT", r.tm_value, ACTUAL),
              ("STATS ALONE", r.price_stats, GOLD), ("END OF SEASON", r.price_end, "#9B8CFF")]
    top = max(v for _, v, _ in prices if pd.notna(v)) * 1.08
    return (f'<div class="px-card"><div class="px-pitch">{sprite}<div class="px-plate">{plate}</div></div><div>'
            f'<div class="px-name">{r["name"].upper()}</div>'
            f'<div class="px-meta">{r.role} · {r.team}{age} · {r.minutes:,} minutes, {int(r.season_goals)} goals, '
            f'{int(r.season_assists)} assists</div>{badges}{meters(prices, top)}'
            f'<p class="px-small" style="margin-top:0.7rem">Predicted today: 80% range {eur(r.price_low)} to '
            f'{eur(r.price_high)}. End of season: {eur(r.end_low)} to {eur(r.end_high)}.</p>'
            f'<p class="tl-muted">{availability(r)}</p></div></div>')


def stat_bars(p: pd.DataFrame) -> str:
    rows = []
    for x in p.itertuples():
        colour = "#4CD964" if x.percentile >= 75 else GOLD if x.percentile >= 40 else ACTUAL
        unit = "" if "%" in x.label else " per 90"
        width = max(2, x.percentile)
        rows.append(f'<div class="px-label">{x.label.upper()}</div><div class="px-bar"><span style="--c:{colour};'
                    f'width:calc({width:.0f}% - 4px)"></span></div><div class="px-value" title="{x.value:.2f}{unit}, '
                    f'compared with {x.compared_with}">{ordinal(x.percentile)}</div>')
    return f'<div class="px-meters">{"".join(rows)}</div>'


def price_chart(r: pd.Series) -> go.Figure:
    rows = [("Predicted price today", r.price_now, r.price_low, r.price_high, FORECAST),
            ("Transfermarkt value", r.tm_value, None, None, INK),
            ("End of 2026/27", r.price_end, r.end_low, r.end_high, FORECAST),
            ("From stats alone", r.price_stats, None, None, NAIVE)]
    rows = [x for x in rows if pd.notna(x[1])]
    fig = go.Figure()
    for name, value, low, high, color in rows:
        if low is not None and pd.notna(low):
            fig.add_trace(go.Scatter(x=[low, high], y=[name, name], mode="lines", line=dict(color=BAND_80, width=14),
                                     hovertemplate=f"80% range {eur(low)} to {eur(high)}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[value], y=[name], mode="markers+text", text=[f"<b>{eur(value)}</b>"],
                                 textposition="top center", textfont=dict(color=color if color != NAIVE else INK_2, size=13),
                                 marker=dict(size=15, color=color, line=dict(width=2, color="white")),
                                 hovertemplate=f"{name}: {eur(value, 2)}<extra></extra>"))
    top = max(v for x in rows for v in (x[1], x[3]) if v is not None and pd.notna(v))
    fig.update_layout(height=70 * len(rows) + 50, showlegend=False, margin=dict(l=10, r=20, t=20, b=10),
                      xaxis=dict(range=[0, top * 1.1], tickprefix="€", tickformat="~s", tickfont=dict(color=MUTED)),
                      yaxis=dict(categoryorder="array", categoryarray=[x[0] for x in rows][::-1], showgrid=False,
                                 tickfont=dict(color=INK, size=13), range=[-0.5, len(rows) - 0.3]))
    return fig


def percentile_chart(p: pd.DataFrame) -> go.Figure:
    unit = ["" if "%" in label else " per 90" for label in p.label]
    fig = go.Figure(go.Bar(
        x=p.percentile, y=p.label, orientation="h", marker=dict(color=FORECAST, cornerradius=4),
        text=[f"{ordinal(q)}  ({v:.1f}%)" if not u else f"{ordinal(q)}  ({v:.2f}{u})"
              for q, v, u in zip(p.percentile, p.value, unit)],
        textposition="outside", textfont=dict(color=INK_2, size=12), cliponaxis=False,
        customdata=p[["peers", "compared_with"]],
        hovertemplate="%{y}: ahead of %{x:.0f}% of %{customdata[0]} players, %{customdata[1]}<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=GRID, width=2, dash="dot"))
    fig.update_layout(height=38 * len(p) + 60, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(range=[0, 135], tickvals=[0, 25, 50, 75, 100]),
                      yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=13)))
    return fig


def render() -> None:
    df, pc, m = load_live(), load_live_percentiles(), load_live_metrics()
    st.title("Premier League players now")
    st.markdown(f'<p class="tl-sub">A price for all {m["players"]} players at Premier League clubs, and where their '
                f'numbers rank in Europe. Matches up to {day(m["last_match"])}; Transfermarkt values as of '
                f'{day(m["value_date"])}.</p>', unsafe_allow_html=True)

    labels = (df.name + " (" + df.team + ")").tolist()
    r = df.iloc[st.selectbox("Player", range(len(labels)), format_func=lambda i: labels[i], help="Type a name to search.")]
    st.markdown(player_card(r), unsafe_allow_html=True)
    if r.method != "full":
        st.markdown('<div class="tl-note">Rough estimate: there is no earlier market value for this player, so the '
                    'price rests on his stats, club and fantasy-football price.</div>', unsafe_allow_html=True)
    elif pd.notna(r.tm_value) and abs(r.price_now / r.tm_value - 1) > 0.25:
        side = "above" if r.price_now > r.tm_value else "below"
        st.markdown(f'<div class="tl-note">The prediction is {abs(r.price_now / r.tm_value - 1) * 100:.0f}% {side} '
                    'Transfermarkt. Either the model is missing something (an injury, hype, a transfer) or the market '
                    'is.</div>', unsafe_allow_html=True)

    st.markdown("### Where he stands in Europe")
    mine = pc[pc.player_id == r.player_id]
    if mine.empty:
        st.info("He has not played enough league minutes this season (450) for a fair ranking.")
    else:
        st.markdown(f'<p class="tl-muted">Percentile among {PLURAL[r.role]} in the Premier League, La Liga, Serie A, '
                    'Bundesliga and Ligue 1. 90th means better than 90% of them.</p>', unsafe_allow_html=True)
        a, b = st.columns([1, 3], gap="large")
        a.metric("Average", ordinal(r.rating), help="The plain average of the bars, which are the metrics "
                 "chosen for his position. It describes his numbers, not his overall quality.")
        with b:
            st.markdown(stat_bars(mine), unsafe_allow_html=True)
        now = mine[mine.compared_with.str.startswith("this season")]
        live = now.label.str.lower().tolist()
        when = now.compared_with.iloc[0].replace("this season", "this season's players") if live else ""
        text = f'Compared with {when}: {", ".join(live)}. ' if live else ""
        st.markdown(f'<p class="tl-muted">{text}All other metrics compare his season so far with full 2025/26 seasons, the '
                    'latest with this detail for all five leagues. High tackles or clearances can also mean his team '
                    'defends a lot.</p>', unsafe_allow_html=True)

    st.markdown("### All players")
    c1, c2, c3 = st.columns(3)
    clubs = c1.multiselect("Club", sorted(df.team.unique()))
    roles = c2.multiselect("Position", list(PLURAL))
    oldest = c3.slider("Maximum age", 16, 42, 42)
    shown = df[(df.team.isin(clubs) if clubs else True) & (df.role.isin(roles) if roles else True)
               & (df.age.fillna(0) < oldest + 1)]
    table = pd.DataFrame({"Player": shown.name, "Club": shown.team, "Position": shown.role, "Age": shown.age,
                          "Predicted (€M)": shown.price_now / 1e6, "Transfermarkt (€M)": shown.tm_value / 1e6,
                          "End of season (€M)": shown.price_end / 1e6, "Stats alone (€M)": shown.price_stats / 1e6,
                          "Avg percentile": shown.rating, "Injured or suspended": shown.games_out,
                          "Fit, not used": shown.games_unused})
    number = st.column_config.NumberColumn
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        c: number(format="%.0f" if c in ("Age", "Avg percentile", "Injured or suspended", "Fit, not used") else "%.1f") for c in table.columns[3:]})

    st.markdown("### How accurate is it?")
    t, mv, old, s = m["test_price"], m["test_price_moved"], m["test_old_value_moved"], m["test_stats_only"]
    e = m["test_end_of_season"]
    k = st.columns(4)
    k[0].metric("Typical miss", pct(t["median_miss_pct"], 0), help=f"Average miss {eur(t['mae'])}.")
    k[1].metric("Within 20% of the real value", pct(t["within_20_pct"], 0))
    k[2].metric("Typical miss, moved values", pct(mv["median_miss_pct"], 0))
    k[3].metric("Old price, same players", pct(old["median_miss_pct"], 0))
    st.markdown(
        f'<p class="tl-muted">Tested on Transfermarkt\'s {day(m["update_date"])} update: {t["players"]} players, each priced '
        'from his value before the update and the matches played by then, by a model that never saw his new value. This is '
        'one update, so expect results to vary. '
        f'<b>From stats alone</b> uses no price, fee or club name, only his output over several seasons. It typically misses by {s["median_miss_pct"]:.0f}%, and still puts players worth €60M or more at about {m["test_stats_only_stars"]["share_of_real_value_pct"]:.0f}% of their real value on average. '
        'Games missed through injury count against a player less than games he was fit for and did not play. '
        f'<b>End of season</b> typically missed by {e["median_miss_pct"]:.0f}% in past seasons (average {eur(e["mae"])}, '
        f'against {eur(e["no_change_mae"])} for assuming no change). These are estimates of Transfermarkt values, not '
        'transfer fees.</p>'
        '<p class="tl-muted">Data: <a href="https://github.com/oladeeayo/pl-catalogue">pl-catalogue</a>, '
        '<a href="https://github.com/vttoly/football-player-stats">football-player-stats</a>, '
        '<a href="https://github.com/m-mahadi/top5-football-dataset">top5-football-dataset</a>. Non-commercial use.</p>',
        unsafe_allow_html=True)
