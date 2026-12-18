"""Style drift: how each player's way of playing has changed, season by season, and which changes are real."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from transferlab_app.core import (ACTUAL, GOLD, GOOD, GRID, INK, INK_2, MUTED, PLOT_CONFIG, PIXEL, load_live,
                                  load_shirt_numbers, load_style)
from transferlab_app.sprites import shirt_svg

ARCHETYPE_COLOUR = {"Penalty-box striker": "#FF5C5C", "Attacking creator": "#FF8A3D", "All-action runner": "#FFD23F",
                    "Deep playmaker": "#4CD964", "Ball-winning midfielder": "#2ED3B7", "Crossing full-back": "#4FA3FF",
                    "Ball-playing centre-back": "#9B8CFF", "Stopper centre-back": "#C9C6D9"}
ARCHETYPE_TEXT = {
    "Penalty-box striker": "shoots a lot, high expected goals, often offside, few passes",
    "Attacking creator": "shoots and creates chances, little defending",
    "All-action runner": "creates, shoots and also tackles and wins ground duels; few passes",
    "Deep playmaker": "many accurate passes, creates chances and crosses, wins the ball back",
    "Ball-winning midfielder": "tackles, intercepts and recovers the ball, passes a lot, rarely shoots",
    "Crossing full-back": "crosses a lot and defends, rarely shoots",
    "Ball-playing centre-back": "many accurate passes, clearances and headers, few tackles",
    "Stopper centre-back": "clearances, headers and interceptions, fewer passes",
}


def ordinal(n: float) -> str:
    n = int(min(99, max(1, round(n))))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def short(season: str) -> str:
    return season[2:]                                  # 2024/25 -> 24/25


def chip(text: str, colour: str) -> str:
    return (f'<span class="px-badge" style="background:{colour};margin:0 6px 6px 0">{html.escape(text.upper())}</span>')


def path(p: pd.DataFrame) -> str:
    """Season-by-season style labels, oldest first."""
    rows = []
    for r in p.itertuples():
        where = r.team if r.league == "Premier League" else f"{r.team}, {r.league}"
        rows.append(f'<div class="sd-season"><span class="sd-year">{short(r.season)}</span>'
                    f'{chip(r.archetype, ARCHETYPE_COLOUR.get(r.archetype, MUTED))}'
                    f'<span class="sd-club">{html.escape(where)} · {int(r.minutes):,} min'
                    + (f' · close to {r.also_close.lower()}' if isinstance(r.also_close, str) and r.also_close else "")
                    + '</span></div>')
    return "".join(rows)


def card(live: pd.Series | None, p: pd.DataFrame, drift: pd.DataFrame, need: int) -> str:
    last = p.iloc[-1]
    team, role = (live.team, live.role) if live is not None else (last.team, "")
    number = load_shirt_numbers().get(int(last.pid))
    shirt = shirt_svg(team, role, last["name"], number, 7)
    moves = drift[drift.pid == last.pid]
    real = int((moves.real_dims >= need).sum())
    summary = (f"{len(p)} seasons on record · {real} of {len(moves)} season-to-season changes bigger than chance"
               if len(moves) else "Only one season on record so far, so there is nothing to compare yet.")
    return (f'<div class="px-card"><div class="px-pitch">{shirt}<div class="px-plate">{html.escape(team.upper())}</div>'
            f'</div><div><div class="px-name">{html.escape(last["name"].upper())}</div>'
            f'<div class="px-meta">{summary}</div>{path(p)}</div></div>')


def heatmap(p: pd.DataFrame, dims: list[dict]) -> go.Figure:
    keys = [d["key"] for d in dims]
    z = p[[f"pct_{k}" for k in keys]].to_numpy().T
    per90 = p[[f"p90_{k}" for k in keys]].to_numpy().T
    unit = ["%" if k == "pass_pct" else " per 90" for k in keys]
    value = [[f" · {per90[i, j]:.2f}{unit[i]}" if not np.isnan(per90[i, j]) else "" for j in range(z.shape[1])]
             for i in range(len(keys))]
    hover = [[f"{dims[i]['label']}, {p.season.iloc[j]}<br>{ordinal(z[i, j])} percentile{value[i][j]}"
              f"<br>{p.source.iloc[j]}, {int(p.minutes.iloc[j]):,} minutes" if not np.isnan(z[i, j]) else ""
              for j in range(z.shape[1])] for i in range(len(keys))]
    labels = [f"{d['label']}" for d in dims]
    fig = go.Figure(go.Heatmap(
        z=z, x=[short(s) for s in p.season], y=labels, zmin=0, zmax=100, xgap=4, ygap=4,
        colorscale=[[0, "#1B2550"], [0.5, "#2F6FD0"], [0.8, "#6FC3FF"], [1, GOLD]],
        text=np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:.0f}")(np.nan_to_num(z))), texttemplate="%{text}",
        textfont=dict(family="Press Start 2P, monospace", size=9, color="#000"), hovertext=hover,
        hovertemplate="%{hovertext}<extra></extra>", colorbar=dict(title="", tickvals=[0, 50, 100], len=0.6,
                                                                    tickfont=dict(color=MUTED), outlinewidth=0)))
    groups, start = [], 0
    for i, d in enumerate(dims + [{"group": None}]):
        if i and d["group"] != dims[i - 1]["group"]:
            groups.append((dims[i - 1]["group"], start, i - 1))
            start = i
    for g, a, b in groups[:-1]:
        fig.add_hline(y=b + 0.5, line=dict(color=INK, width=2))
    fig.update_layout(height=34 * len(dims) + 70, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(side="top", tickfont=dict(family="Press Start 2P, monospace", size=10, color=INK),
                                 showgrid=False),
                      yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=12)))
    return fig


def change_chart(row: pd.Series, a: pd.Series, b: pd.Series, dims: list[dict]) -> go.Figure:
    """Each change against the band chance alone could produce."""
    keys = [d["key"] for d in dims]
    labels = [d["label"] for d in dims]
    delta = np.array([row[f"d_{k}"] for k in keys], float)
    band = np.array([row[f"band_{k}"] for k in keys], float)
    real = np.array([bool(row[f"real_{k}"]) for k in keys])
    colour = np.where(~real, MUTED, np.where(delta > 0, GOOD, ACTUAL))
    hover = [f"{lab}: {ordinal(a[f'pct_{k}'])} → {ordinal(b[f'pct_{k}'])} percentile<br>"
             f"Chance alone: up to ±{bd:.0f}<br>{'Real change' if r else 'Within chance'}"
             for lab, k, bd, r in zip(labels, keys, band, real)]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=2 * band, base=-band, orientation="h", width=0.8, name="Chance alone",
                         marker=dict(color="rgba(140,138,168,0.22)", line=dict(width=0)), hoverinfo="skip"))
    fig.add_trace(go.Bar(y=labels, x=delta, orientation="h", width=0.45, name="Change", marker=dict(color=colour),
                         hovertext=hover, hovertemplate="%{hovertext}<extra></extra>"))
    lim = max(60, float(np.nanmax(np.abs(np.r_[delta, band]))) + 8)
    fig.add_vline(x=0, line=dict(color=INK, width=2))
    fig.update_layout(barmode="overlay", height=30 * len(dims) + 70, showlegend=False,
                      margin=dict(l=10, r=10, t=10, b=30),
                      xaxis=dict(range=[-lim - 4, lim + 4], title=dict(text="Change in percentile", font=dict(color=MUTED)),
                                 zeroline=False),
                      yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=12)))
    return fig


def changes_text(row: pd.Series, a: pd.Series, b: pd.Series, dims: list[dict], limit: int = 99) -> str:
    real = [d for d in dims if row[f"real_{d['key']}"]]
    real.sort(key=lambda d: -abs(row[f"d_{d['key']}"]))
    out = []
    for d in real[:limit]:
        k = d["key"]
        arrow = "▲" if row[f"d_{k}"] > 0 else "▼"
        out.append(f"{arrow} {d['label']} ({ordinal(a[f'pct_{k}'])} → {ordinal(b[f'pct_{k}'])})")
    return ", ".join(out)


def verdict(row: pd.Series, drift: pd.DataFrame, need: int) -> str:
    n = int(row.real_dims)
    if n < need:
        return (f"No clear change of style: {n} of 15 numbers moved further than chance allows, and luck alone "
                f"often moves one or two. It takes {need}.")
    share = (drift.gap < row.gap).mean() * 100
    return (f"A real change of style: {n} of 15 numbers moved further than chance allows. Overall it is bigger than "
            f"{share:.0f}% of the season-to-season changes on record.")


def leaderboard(drift: pd.DataFrame, profiles: pd.DataFrame, dims: list[dict], season: str, need: int) -> pd.DataFrame:
    now = drift[drift.to == season].sort_values(["real_dims", "real_change"], ascending=False)
    now = now[now.real_dims >= need].head(15)
    prof = profiles.set_index(["pid", "season"])
    rows = []
    for _, r in now.iterrows():
        a, b = prof.loc[(r.pid, r["from"])], prof.loc[(r.pid, r.to)]
        rows.append({"Player": b["name"], "Club now": b.team, "Then": f"{a.archetype} ({short(r['from'])})",
                     "Now": b.archetype, "Change": r.gap, "Chance alone": r.chance,
                     "Real changes": changes_text(r, a, b, dims, 3)})
    return pd.DataFrame(rows)


CSS = f"""<style>
.sd-season {{ display: flex; align-items: center; gap: 0.6rem; margin: 0.35rem 0; flex-wrap: wrap; }}
.sd-year {{ font-family: {PIXEL}; font-size: 0.62rem; color: {GOLD}; width: 3.4rem; }}
.sd-club {{ color: {INK_2}; font-size: 0.86rem; }}
.sd-big {{ font-family: {PIXEL}; font-size: 1.6rem; color: {GOLD}; text-shadow: 3px 3px 0 #000; }}
</style>"""


def render() -> None:
    profiles, drift, m = load_style()
    dims, need = m["dims"], m["real_dims_needed"]
    live = load_live().set_index("player_id")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Style drift")
    st.markdown(
        f'<p class="tl-sub">How each player\'s way of playing has changed since 2020/21. Every season gets 15 numbers, '
        'each ranked against that season\'s Premier League outfield players. A change only counts when it is bigger '
        'than luck and differences between data sources can explain.</p>', unsafe_allow_html=True)

    counts = profiles.groupby("pid").size()
    pids = counts[counts >= 2].index.tolist() + counts[counts < 2].index.tolist()
    names = profiles.drop_duplicates("pid", keep="last").set_index("pid")
    label = {p: f"{names.at[p, 'name']} ({live.at[p, 'team'] if p in live.index else names.at[p, 'team']})"
             for p in pids}
    order = sorted(pids, key=lambda p: (counts[p] < 2, label[p]))
    default = drift.groupby("pid").real_dims.sum().idxmax()
    pid = st.selectbox("Player", order, index=order.index(default), format_func=label.get,
                       help="Players with at least two seasons on record come first. Type a name to search.")
    p = profiles[profiles.pid == pid].sort_values("season").reset_index(drop=True)
    st.markdown(card(live.loc[pid] if pid in live.index else None, p, drift, need), unsafe_allow_html=True)

    st.markdown("### Season by season")
    st.markdown('<p class="tl-muted">Percentile against Premier League outfield players with 900+ minutes that season '
                f'({m["current_min_minutes"]}+ so far this season). Seasons abroad are ranked against the same '
                'Premier League players. Hover for details (per-90 numbers are shown for Premier League site and Opta seasons).</p>', unsafe_allow_html=True)
    st.plotly_chart(heatmap(p, dims), width="stretch", config=PLOT_CONFIG)

    moves = drift[drift.pid == pid].reset_index(drop=True)
    if len(moves):
        st.markdown("### What changed")
        names_ = [f"{r['from']} → {r.to}" for _, r in moves.iterrows()]
        pick = st.select_slider("Seasons", names_, value=names_[-1]) if len(names_) > 1 else names_[0]
        row = moves.iloc[names_.index(pick)]
        a = p[p.season == row["from"]].iloc[0]
        b = p[p.season == row.to].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Style change", f"{row.gap:.0f}", help="Average move of the 15 percentiles, in percentile points.")
        c2.metric("Chance alone", f"{row.chance:.0f}",
                  help="The average move luck and data differences would produce for these minutes, with no real change.")
        c3.metric("Real dimensions", f"{int(row.real_dims)} of {len(dims)}",
                  help="Numbers that moved further than chance allows (95% band).")
        notes = []
        if row.new_club:
            notes.append(f"changed club ({a.team} → {b.team})")
        if row.new_source:
            notes.append(f"data source changed ({a.source} → {b.source}); the bands allow for it")
        if a.archetype != b.archetype:
            notes.append(f"style label changed: {a.archetype} → {b.archetype}")
        text = changes_text(row, a, b, dims)
        st.markdown(f'<div class="tl-note"><b>{verdict(row, drift, need)}</b>'
                    + (f"<br>Real changes: {text}." if text else "")
                    + (f"<br>Also: {'; '.join(notes)}." if notes else "") + "</div>", unsafe_allow_html=True)
        st.plotly_chart(change_chart(row, a, b, dims), width="stretch", config=PLOT_CONFIG)
        st.markdown('<p class="tl-muted">Grey band: how far chance alone could move each number with these minutes '
                    '(and a change of data source, if there was one). Coloured bars went beyond it: green up, '
                    'orange down. Grey bars stayed inside it.</p>', unsafe_allow_html=True)

    season = m["seasons"][-1]
    st.markdown(f"### Biggest style changes in {season}")
    st.markdown(f'<p class="tl-muted">This season so far against each player\'s previous season, largest real change '
                'first. Early in a season the bands are wide, so only big changes show.</p>', unsafe_allow_html=True)
    board = leaderboard(drift, profiles, dims, season, need)
    if board.empty:
        st.info("No player has changed style by more than chance allows yet this season.")
    else:
        num = st.column_config.NumberColumn
        st.dataframe(board, hide_index=True, width="stretch",
                     column_config={"Change": num(format="%.0f"), "Chance alone": num(format="%.0f"),
                                    "Real changes": st.column_config.TextColumn(width="large")})

    st.markdown("### The eight styles")
    st.markdown("".join(f'<div class="sd-season">{chip(n, ARCHETYPE_COLOUR[n])}<span class="sd-club">'
                        f'{ARCHETYPE_TEXT[n]}</span></div>' for n in ARCHETYPE_COLOUR), unsafe_allow_html=True)
    st.markdown('<p class="tl-muted">Found by clustering every Premier League season since 2020/21 (k-means, 8 groups); '
                'the names describe each group\'s centre. Style is a spectrum, so many players sit between two '
                'groups and the label can flip with a small change. The numbers above are what to trust.</p>',
                unsafe_allow_html=True)

    st.markdown("### Can you trust it?")
    s, src = m["self_match"], m["source_check"]
    k = st.columns(4)
    k[0].metric("Recognised next season", f"{s['top1_pct']:.0f}%",
                help=f"Out of about {round(100 / s['chance_top1_pct'])} players, his own next season is the closest "
                     f"fingerprint {s['top1_pct']:.0f}% of the time, and in the closest five {s['top5_pct']:.0f}% of "
                     f"the time ({s['pairs']} cases). Guessing would manage {s['chance_top1_pct']:.1f}%.")
    k[1].metric("Typical change, chance", f"{m['typical_change']:.0f} vs {m['typical_chance']:.0f}",
                help="Most of a typical season-to-season change is luck: that is why each change is tested.")
    k[2].metric("Real change: moved vs stayed", f"{m['share_real_moved']:.0f}% vs {m['share_real_stayed']:.0f}%",
                help=f"Share of season-to-season changes that pass the test, for players who changed club "
                     f"({m['pairs_moved']}) and those who stayed ({m['pairs_stayed']}). A move should change a "
                     "player's style more often, and it does. Luck alone would pass about 4% of the time.")
    k[3].metric("Same season, two sources", f"{src['same_player_gap']:.0f} vs {src['different_player_gap']:.0f}",
                help=f"2024/25 is in both the Premier League site data and SofaScore. The same player's two "
                     f"fingerprints differ by {src['same_player_gap']:.1f} points on average ({src['players']} players), "
                     f"two different players by {src['different_player_gap']:.0f}.")
    nc = m["noise_check"]
    st.markdown(
        f'<p class="tl-muted">How the chance bands are set: each number is redrawn 300 times with the same minutes '
        'to see how far luck moves its percentile. A check on this season\'s matches (odd against even gameweeks, '
        f'{nc["players"]} players) found real match-to-match swings {nc["inflation_used"]:.1f} times bigger than that '
        'simulation, so every band is widened to match. Where the data source changes between two seasons, the band '
        'also includes the gap measured between the two sources on the same 2024/25 matches.</p>',
        unsafe_allow_html=True)
    st.markdown(
        '<p class="tl-muted">Limits: these are event counts, not tracking data, so off-ball runs and pressing shape are '
        'missing, and dribbles are left out because this season\'s data does not have them. A team that has less of '
        'the ball makes its players tackle more, so part of a change can be the team, not the player: check the club '
        'column. Sources: Premier League site stats (2020/21 to 2023/24), SofaScore via '
        '<a href="https://github.com/m-mahadi/top5-football-dataset">top5-football-dataset</a> (2024/25, 2025/26) and '
        'Opta via <a href="https://github.com/oladeeayo/pl-catalogue">pl-catalogue</a> (this season, updated weekly).</p>',
        unsafe_allow_html=True)
