"""How it works: data, prices, accuracy, limits, and where the project started."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from transferlab_app.core import FORECAST, INK_2, NAIVE, PLOT_CONFIG, eur, load_live_metrics, load_metrics, pct
from transferlab_app.views.live import day


def accuracy_chart(m: dict) -> go.Figure:
    end = m["test_end_of_season"]
    rows = [("Price today, all players", m["test_price"]["mae"], m["test_old_value"]["mae"]),
            ("Price today, players whose value moved", m["test_price_moved"]["mae"], m["test_old_value_moved"]["mae"]),
            ("End of season", end["mae"], end["no_change_mae"])]
    names = [r[0] for r in rows]
    fig = go.Figure()
    for label, i, color in [("TransferLab", 1, FORECAST), ("Assuming the price stays the same", 2, NAIVE)]:
        fig.add_trace(go.Bar(y=names, x=[r[i] for r in rows], name=label, orientation="h",
                             marker=dict(color=color, cornerradius=4), text=[eur(r[i]) for r in rows],
                             textposition="outside", textfont=dict(color=INK_2, size=12), cliponaxis=False, hoverinfo="skip"))
    fig.update_layout(height=320, barmode="group", legend=dict(y=1.02, traceorder="normal"), margin=dict(l=10, r=40, t=40, b=10),
                      xaxis=dict(visible=False, range=[0, max(max(r[1:]) for r in rows) * 1.15]),
                      yaxis=dict(autorange="reversed", showgrid=False))
    return fig


def render() -> None:
    m, old = load_live_metrics(), load_metrics()["final_test"]
    price, moved, before = m["test_price"], m["test_price_moved"], m["test_old_value_moved"]
    stats, stars, hurt = m["test_stats_only"], m["test_stats_only_stars"], m["test_stats_only_injured"]
    none, end = m["test_no_earlier_value"], m["test_end_of_season"]

    st.title("How it works")
    st.markdown('<p class="tl-sub">TransferLab learns how the market has priced players, then prices everyone in the '
                'Premier League today. All accuracy figures come from players or seasons the model had not seen.</p>',
                unsafe_allow_html=True)

    st.markdown("### Three prices for every player")
    st.markdown(
        "| Price | Question it answers | What it uses | Typical miss |\n|---|---|---|---|\n"
        "| **Predicted price today** | What would Transfermarkt say now? | His value before the last Transfermarkt update, "
        f"this season's matches, age, contract, fee and club | {pct(price['median_miss_pct'], 0)} |\n"
        "| **From stats alone** | What do his performances say? | Up to three seasons of output, career, age, position, "
        f"contract and team results. No price, fee or club name | {pct(stats['median_miss_pct'], 0)} |\n"
        "| **End of season** | Where is his value heading? | His current value, recent change, career peak, age and "
        f"position | {pct(end['median_miss_pct'], 0)} |")

    st.markdown("### How accurate is it?")
    st.markdown(f'<p class="tl-muted">Average error, lower is better. "Price today" is tested on the {day(m["update_date"])} '
                'Transfermarkt update, "End of season" on 2023/24 to 2025/26.</p>', unsafe_allow_html=True)
    st.plotly_chart(accuracy_chart(m), width="stretch", config=PLOT_CONFIG)
    st.markdown(f"- **Tested blind.** Each player is priced by a model that never saw his own new value.\n"
                f"- **Compared with doing nothing.** Many values do not change in an update, so keeping the old price is hard "
                f"to beat. On the {moved['players']} players whose value moved, the typical miss was "
                f"{moved['median_miss_pct']:.0f}%, against {before['median_miss_pct']:.0f}% for the old price.\n"
                f"- **It is a single update.** The models were also compared on that same update, so the figures may be slightly "
                f"optimistic. The weekly record on the home page is the real test.")

    st.markdown("### Injured or benched?")
    st.markdown("A player who is injured and a player who is not picked both show zero minutes. TransferLab checks weekly "
                "injury lists, measures playing time only over games a player was available for, and tells the model why he "
                "missed the rest.")

    st.markdown("### Percentiles in Europe")
    st.markdown("Each player is ranked against his own position in the Premier League, La Liga, Serie A, Bundesliga and "
                "Ligue 1, on metrics chosen for that position. Goals, assists, shots on target and goalkeeping results use "
                "this season. The rest compare with full 2025/26 seasons, the latest with that detail for all five leagues. "
                "He needs 450 league minutes.")

    st.markdown("### Style drift")
    st.markdown("Each season becomes 15 numbers (shots, chances created, passes, tackles, headers and more), each "
                "ranked against that season's Premier League outfield players. Comparing seasons shows how a player's "
                "role has changed. A number only counts as changed when it moves further than luck could move it with "
                "those minutes; the luck band was checked against real match-to-match swings, and widened where the "
                "data source changes. Three or more such numbers make a real change of style.")

    st.markdown("### Where it goes wrong")
    st.markdown(f"- **Superstars:** from stats alone, players worth €60M or more come out at about "
                f"{stars['share_of_real_value_pct']:.0f}% of their market value.\n"
                f"- **Long-term injured players** come out at about {hurt['share_of_real_value_pct']:.0f}% from stats alone.\n"
                f"- **Players with no earlier value**, mostly youngsters, get a rough price. That method typically misses by "
                f"{none['median_miss_pct']:.0f}%, and probably more for them.\n"
                "- **Things it cannot see:** hype, dressing-room issues, a club's need to sell, or a transfer in progress.\n"
                "- **Transfermarkt values are estimates**, not transfer fees.")

    st.markdown("### How it stays up to date")
    st.markdown(f"Every Wednesday an automated job downloads new data, re-prices every player, saves that week's gaps and "
                f"publishes the result. Saved gaps are never edited. The data now covers matches up to {day(m['last_match'])} "
                f"and Transfermarkt values from {day(m['value_date'])}.")

    st.markdown("### How it started")
    st.markdown(
        f"The first version forecast a player's value one season ahead, using 60 features from 1,666 past player-seasons. On "
        f"the 2024/25 test season its average error was {eur(float(old['mae_eur']), 2)}, against "
        f"{eur(float(old['naive_mae_eur']), 2)} for assuming no change, an {float(old['mae_improvement_pct']):.0f}% "
        "improvement. Checking it exposed the problems the live version was built to fix:\n"
        "- It left out about 40% of each season's players, mainly those who left the league or were relegated.\n"
        "- It matched players by name, so 41 of them, including Rodri and Alisson, had no market history.\n"
        "- It could only describe past seasons, not price anyone today.")
    st.markdown('<p class="tl-muted">Full method and code: '
                '<a href="https://github.com/su9ha7/transferlab">github.com/su9ha7/transferlab</a>. Data: '
                '<a href="https://github.com/oladeeayo/pl-catalogue">pl-catalogue</a>, '
                '<a href="https://github.com/vttoly/football-player-stats">football-player-stats</a>, '
                '<a href="https://github.com/m-mahadi/top5-football-dataset">top5-football-dataset</a>. '
                'Non-commercial use.</p>', unsafe_allow_html=True)
