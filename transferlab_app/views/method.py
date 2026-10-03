"""Methodology, evaluation integrity and limitations."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from transferlab_app.core import ACTUAL, BAND_80, FORECAST, GRID, INK, INK_2, MUTED, NAIVE, PLOT_CONFIG


def validation_timeline() -> go.Figure:
    folds = [("Fold 1", [2020], 2021), ("Fold 2", [2020, 2021], 2022), ("Fold 3", [2020, 2021, 2022], 2023),
             ("Final test", [2020, 2021, 2022, 2023], 2024)]
    fig = go.Figure()
    for label, train, test in folds:
        fig.add_trace(go.Bar(y=[label], x=[len(train)], base=[min(train) - 0.45], orientation="h",
                             marker=dict(color=NAIVE, cornerradius=4), name="Train", showlegend=label == "Fold 1",
                             width=0.55, hovertemplate=f"Train {train[0]}–{train[-1]}<extra></extra>"))
        fig.add_trace(go.Bar(y=[label], x=[0.9], base=[test - 0.45], orientation="h",
                             marker=dict(color=FORECAST if test < 2024 else INK, cornerradius=4),
                             name="Validate" if test < 2024 else "Final test (run once)",
                             showlegend=label in ("Fold 1", "Final test"), width=0.55,
                             hovertemplate=f"Evaluate {test}<extra></extra>"))
    fig.update_layout(barmode="overlay", height=260, yaxis=dict(autorange="reversed", showgrid=False),
                      xaxis=dict(tickvals=[2020, 2021, 2022, 2023, 2024],
                                 ticktext=["2020/21", "2021/22", "2022/23", "2023/24", "2024/25"], showgrid=False),
                      legend=dict(y=1.12), margin=dict(t=40))
    return fig


def render() -> None:
    st.title("Methodology")
    st.markdown('<p class="tl-sub">How the forecasts were built and tested, what was done to avoid using future '
                'information, and what the model cannot know.</p>', unsafe_allow_html=True)

    st.markdown("### Target and forecast")
    st.markdown(
        "- **Target:** the log change in Transfermarkt value, `log(next value / current value)`.\n"
        "- **Forecast:** current value × exp(predicted log change).\n"
        "- **Current value:** the last Premier League valuation of the season (1 Aug to 31 Jul). "
        "**Next value:** the same, one season later.\n"
        "- **Metric:** mean absolute error in euros. **Baseline:** naive persistence (next value = current value).")

    st.markdown("### Temporal validation")
    st.plotly_chart(validation_timeline(), width="stretch", config=PLOT_CONFIG)
    st.markdown(
        "A random train/test split was avoided: it would let the model learn from seasons after the one it "
        "predicts, and would put the same player in both training and test data. Each fold trains only on "
        "earlier seasons. Imputation medians are fitted on the training rows only.")

    st.markdown("### Model")
    st.markdown(
        "Random Forest regressor (500 trees, `max_features=0.5`, `min_samples_leaf=10`, seed 42) on 60 features: "
        "value, age, minutes and appearances; season-specific position; position-specific per-90 statistics; "
        "a within-position value percentile; and 19 Transfermarkt valuation-history features. Per-90 statistics "
        "are used as recorded; the 450-minute rule from earlier experiments is not part of the final pipeline.")

    st.markdown("### Preventing temporal leakage")
    st.markdown(
        "- **Valuation history** uses only valuations dated on or before 30 June after the season.\n"
        "- **Position** is derived from that season's historical lineups (most common position across Premier "
        "League starts; wing-back/wide-midfield slots do not vote because they are ambiguous). An earlier version "
        "took position from a present-day player snapshot; correcting it changed 76 of 1,666 player-seasons and "
        "moved validation MAE by only +0.13%. It was fixed for validity, not accuracy.\n"
        "- **Contract data** was excluded: the available contract dates are current snapshots, not historical.\n"
        "- The pipeline is described as *designed to prevent* temporal leakage, not proven leakage-free.")

    st.markdown("### Evaluation integrity")
    st.markdown(
        '<div class="tl-note">An earlier 46-feature model was evaluated on 2024 (MAE €7.03M, 18.1% better than '
        'naive) before the final 60-feature set was chosen. That result is not reported as the test result. The '
        'final model was then evaluated on 2024 exactly once, after all choices were frozen: MAE €7.05M, 17.9% '
        'better than naive. Because 2024 had been seen once before, it is a held-out test but not a pristine one. '
        'The three validation seasons were also reused for many decisions, so their figures are optimistic.</div>',
        unsafe_allow_html=True)

    st.markdown("### Empirical forecast range")
    st.markdown(
        "The ranges are the 10th–90th (80%) and 5th–95th (90%) percentiles of past forecast errors, scaled to "
        "the player's current value, calibrated on 2021 to 2023 and applied unchanged to 2024. They are **not "
        "confidence intervals** and future coverage is not guaranteed. On 2024 the 80% range held 77.6% of "
        "outcomes and the 90% range 90.4%, but coverage was much lower for players under 20 and for low-value "
        "players.")

    st.markdown("### Limitations")
    st.markdown(
        "- The model predicts the **next Transfermarkt valuation**, a crowd-sourced estimate, not a transfer fee.\n"
        "- Injuries, transfers, contract situations, manager changes, breakout performances and wider market "
        "forces are not fully captured.\n"
        "- Almost all of the gain comes from players aged 26 and over. For younger players the model is roughly "
        "level with simply assuming no change (in the 2024 test it was worse for under-20s), because breakouts "
        "are rare (about 4% of player-seasons double in value) and their size is not predictable from these "
        "features.\n"
        "- Small dataset: 1,666 player-seasons, Premier League only, players with valuations in consecutive seasons "
        "(players who leave the league drop out).\n"
        "- Market value already reflects public information, so gains over the naive baseline are modest by design.")
    st.markdown('<p class="tl-muted">Data: Transfermarkt (via the transfermarkt-datasets project), Premier League '
                'match statistics, SofaScore goalkeeper statistics.</p>', unsafe_allow_html=True)
