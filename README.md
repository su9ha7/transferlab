# TransferLab: Which Premier League Players Are Worth Their Price Tag?

TransferLab prices every current Premier League player twice: once as the market would, and once from his performances alone. The gap shows what his stats cannot explain. It re-prices everyone weekly and keeps a dated record, so the gaps can be checked against later Transfermarkt updates.

![Worth the price tag?](docs/screenshots/price_tags.png)

The live model is described in [section 12](#12-live-prices-and-europe-percentiles-202627). Sections 1 to 11 describe the original season-ahead model it grew from.

## The original model

TransferLab forecasts a Premier League player's **next-season Transfermarkt market value** from their current value, age, playing time, position-specific per-90 statistics and recent market-value history. It uses a Random Forest trained on chronologically ordered player-seasons.

**Final held-out result (2024 season, evaluated once):** MAE **€7.05M** vs **€8.59M** for a no-change baseline, a **17.9%** improvement over 335 players. Rolling validation 2021–2023: MAE €6.26M, **11.8%** better than the baseline. An earlier model had also been scored on 2024 before the final feature set was chosen; see [Evaluation integrity](#7-evaluation-integrity).

---

## 1. Problem

Transfermarkt market values are crowd-sourced estimates that are revised a few times per season. The task is to predict the value a player will have one season later.

- **Target:** `log_value_change = log(next_market_value_eur / current_market_value_eur)`
- **Forecast:** `predicted_next_value = current_market_value_eur × exp(predicted_log_change)`
- **Metric:** mean absolute error (MAE) in euros on next-season value
- **Baseline:** naive persistence, where next value = current value

Market value is already a strong forecast, because it prices in public information. The model can only add value where the market is slow or systematically biased, so improvements over persistence are expected to be modest.

## 2. Data

| Source | Used for |
|---|---|
| Transfermarkt datasets (DuckDB: valuations, lineups, games, transfers, players) | market values, target, age, minutes/appearances, season-specific position, market-history features |
| Premier League stats archive (per-player season stats by position) | per-90 attacking / midfield / defensive statistics |
| SofaScore goalkeeper season stats | goalkeeper per-90 statistics |
| REEP identity register | cross-provider player ID matching |

- **Official modelling dataset:** `data/processed/market_acceleration_features_2020_2024_season_position.csv`, with 1,666 player-seasons, 686 players and seasons 2020–2024 (334 / 321 / 335 / 341 / 335 rows).
- **Archived reference:** `data/processed/market_acceleration_features_2020_2024.csv`, the same data with the old snapshot positions. It is kept unchanged for comparison and is no longer a model input.
- **Season convention:** season `2023` means 2023-24. The current value is the last Premier League valuation between 1 Aug 2023 and 31 Jul 2024. The target is the same quantity one season later.
- **Population:** players with Premier League valuations in two consecutive seasons. Players who leave the league or retire have no target and are excluded, which is a survivorship effect.

Raw data (`data/raw/`, about 540 MB including a 210 MB DuckDB file) is **not committed**. Processed CSVs needed to reproduce modelling and tests are committed under `data/processed/`.

## 3. Features (60)

| Group | Count | Examples |
|---|---|---|
| Universal | 8 | current value, age, minutes, appearances, assists/xG/xA per 90, average league position |
| Position one-hot | 4 | `pos_Attack`, `pos_Midfield`, `pos_Defender`, `pos_Goalkeeper` |
| Position-specific per 90 | 26 | shots, box touches, key passes, recoveries, tackles, aerial duels, saves… (filled only for the player's own position) |
| Context | 3 | 1-year value change, 1-year minutes change, value percentile within season × position |
| Transfermarkt market history | 19 | 3/6/12-month value change, trend, volatility, revision counts, days since last update |

- **450-minute rule: not part of the official pipeline.** Earlier 41-feature experiments set per-90 features to missing below 450 minutes, but the finalized 60-feature script (`generate_locked_rf_predictions.py`) does **not** apply it; per-90 values are used as-is.
- **Imputation:** medians are fitted on the training fold only.
- **Market-history features** use only valuations dated on or before 30 June following the season.

## 4. Model

```python
RandomForestRegressor(n_estimators=500, max_features=0.5, min_samples_leaf=10,
                      random_state=42, n_jobs=-1)
```

The official script is `scripts/generate_locked_rf_predictions.py`. It reads the season-position dataset and writes `data/processed/locked_rf_predictions_2021_2023.csv`. `scripts/build_prediction_intervals.py` then writes `predictions_with_intervals.csv` and `prediction_interval_results.csv`.

**Official environment:** Python 3.14, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 (pinned in `requirements.txt`). With these versions the archived pre-correction predictions were reproduced exactly; Random Forest output can change across scikit-learn versions.

## 5. Validation methodology

Rolling, chronological validation. A random split would let the model learn from future seasons and would put the same player in both train and test.

```
Fold 1   train 2020                  -> validate 2021
Fold 2   train 2020-2021             -> validate 2022
Fold 3   train 2020-2022             -> validate 2023
Final    train 2020-2023             -> test 2024   (locked; evaluated once)
```

## 6. Results

### Final locked test: train 2020–2023, test 2024 (run once)

| Metric | Random Forest | Naive (next = current) | Improvement |
|---|---|---|---|
| MAE | €7,054,359 | €8,590,746 | **17.88%** |
| RMSE | €11,255,854 | €12,436,116 | 9.49% |
| Median absolute error | €3,915,005 | €5,000,000 | 21.70% |

335 predictions. The model was closer than the naive baseline for 67.8% of players. Full output: `data/processed/final_2024_evaluation_predictions.csv`, `final_2024_evaluation_metrics.csv`, `reports/final_2024_evaluation.md` (`scripts/final_2024_evaluation.py`).

### Rolling validation (season-position pipeline)

| Season | Rows | RF MAE | Naive MAE | Improvement | RF RMSE |
|---|---|---|---|---|---|
| 2021 | 321 | €6.59M | €7.50M | 12.2% | €10.65M |
| 2022 | 335 | €5.86M | €6.20M | 5.4% | €9.76M |
| 2023 | 341 | €6.36M | €7.61M | 16.5% | €9.98M |
| **2021–23** | **997** | **€6.26M** | **€7.10M** | **11.8%** | **€10.13M** |
| **2024 (test)** | **335** | **€7.05M** | **€8.59M** | **17.9%** | **€11.26M** |

How to read this:
- The improvement varies widely by season (5.4% to 17.9%). 2024 was a hard season for the naive baseline, so its 17.9% should not be read as the typical gain. A fair summary is **roughly 12–18% lower error than assuming no change**.
- The three validation seasons were reused for every feature and model decision, so their figures are optimistically biased.
- The pre-correction validation predictions (pooled MAE €6,257,113, 11.9%) are archived in `data/processed/archive/pre_position_correction/`.

## 7. Evaluation integrity

> **An earlier 46-feature model was evaluated on 2024 before the final 60-feature feature set was selected.**

- `scripts/python_model_test.py` (output: `data/processed/final_2024_test_predictions.csv`, `final_model_summary.txt`) trained an earlier 46-feature model on 2020–2023 and scored 2024: MAE €7.03M against €8.59M naive (18.1%).
- The 19 market-history features and the season-position correction came after that result had been seen. That earlier result is **not** treated as an unbiased evaluation and is not the project's reported test result; its files are kept as a record.
- After every feature, model and data decision was frozen, the final 60-feature pipeline was evaluated on 2024 **exactly once** (`scripts/final_2024_evaluation.py`, which refuses to run again once its output exists). Nothing was changed afterwards.
- Because 2024 had been seen once before, the final result is a **held-out evaluation, not a pristine one**.

## 8. Uncertainty: empirical forecast range

`scripts/build_prediction_intervals.py` builds an **empirical forecast range** from the 2021–2023 rolling-validation errors: the 10th–90th percentile (80%) and 5th–95th percentile (90%), both as absolute euro errors and as errors scaled by the player's current value. The calibrated ranges were applied **unchanged** to 2024.

| Range | Nominal | Coverage on 2021–23 (in-sample) | **Coverage on 2024 (held-out)** |
|---|---|---|---|
| Absolute | 80% | 79.9% | **77.3%** |
| Absolute | 90% | 90.0% | **86.0%** |
| Value-scaled | 80% | 77.2% | **77.6%** |
| Value-scaled | 90% | 89.1% | **90.4%** |

- The 2021–23 coverage is in-sample by construction; only the 2024 column is independent evidence.
- Overall coverage on 2024 is close to nominal, but **uneven**. For the value-scaled 80% range: players under 20 had 56% coverage, €1–5M players 33%, and players over €50M 89%. The absolute range covered only 39% of €50M+ players.
- The dashboard shows the value-scaled range. These are empirical forecast ranges, **not confidence intervals**, and future coverage is not guaranteed.

## 9. Error analysis: final test 2024

| Age | Rows | MAE | vs naive | | Current value | Rows | MAE | vs naive |
|---|---|---|---|---|---|---|---|---|
| <20 | 27 | €11.00M | **−11.0%** | | <€1M | 3 | €3.74M | +8.4% |
| 20–22 | 69 | €9.45M | +13.6% | | €1–5M | 15 | €3.27M | +13.5% |
| 23–25 | 89 | €10.56M | +0.2% | | €5–10M | 40 | €2.83M | +39.7% |
| 26–29 | 100 | €4.13M | +41.2% | | €10–25M | 116 | €5.49M | +21.7% |
| 30+ | 50 | €1.22M | +71.0% | | €25–50M | 115 | €7.48M | +18.9% |
| | | | | | €50M+ | 46 | €15.06M | +7.4% |

By position (season-specific): goalkeepers +43.0%, midfielders +22.6%, defenders +15.6%, attackers +12.3% versus naive.

- **Almost all of the gain comes from players aged 26 and over.** In rolling validation the model was roughly level with the naive baseline for every age band under 26 (+0.9%, −1.4%, −1.7%) and 30–50% better for older players. In 2024 it was worse than naive for under-20s.
- The largest 2024 misses are breakouts and star re-ratings: Erling Haaland (forecast €144M, actual €200M), Igor Thiago (€15M → €65M), Rodri (€93M → €50M), Nico O'Reilly (€27M → €70M).
- Breakouts (≥2× in one season) are rare, about 4% of rows. A breakout classifier ranked candidates well, but the size of a breakout could not be predicted, and mixture and two-stage models did not beat the Random Forest.

## 10. Data correction: season-specific position

**Issue:** `position` came from Transfermarkt's `players` table, which is a single current snapshot. For all 1,666 rows it equalled today's position, so historical rows carried information from after the season.

**Fix: season-level position mapping.** Position is re-derived for each player-season from historical Transfermarkt `game_lineups`, using `scripts/audit_position_history.py` with the **`wide_neutral` policy**:
- The season position is the most common position group (Attack, Midfield, Defender, Goalkeeper) across the player's Premier League starts that season, using Transfermarkt's own slot-to-group mapping.
- Left and Right Midfield slots are excluded from the vote, because they hold both wing-backs and wide midfielders.
- Fallbacks: starts in all competitions, then bench listings. If a player's only starts were in wide slots, the snapshot position is kept and the row is flagged (10 rows). One tie keeps the snapshot.
- An alternative policy that counts every slot as-is (`tm_taxonomy`) would change 117 rows. It was not used, because it relabels wing-backs as midfielders.

**Impact on the data:**
- **76 of 1,666 player-seasons (4.6%)**, across 53 players, change position: 14 in 2020, 42 in the 2021–2023 validation seasons and 20 in 2024. No row lacks historical data, and goalkeepers are unchanged.
- `scripts/apply_season_positions.py` rebuilds only the position-dependent columns: the `pos_*` flags, the position-specific per-90 stats, and the within-position value and minutes percentiles. Before writing the corrected file, it proves that it reproduces the original dataset exactly when given the old snapshot positions. All other columns are byte-identical.

**Impact on performance (`reports/position_correction_comparison.md`):** under the identical 60-feature methodology, mean rolling-validation MAE changed by **+€7,833 (+0.13%)**: 2021 +0.11%, 2022 +0.32%, 2023 −0.04%. A player-level bootstrap interval of −€15.9k to +€30.8k includes zero. Rows whose position changed improved by €191k MAE; the remaining rows were €17k worse.

**Why it was made:** the correction was made for **temporal validity, not to improve performance**. The snapshot position used information from after the season, and the corrected data removes that leak at essentially no cost in accuracy.

**Outputs:**
- Corrected dataset (official input): `data/processed/market_acceleration_features_2020_2024_season_position.csv`. The original is kept unchanged as an archived reference.
- Audit and impact reports: `reports/position_audit_*`, `reports/position_correction_*`.

## 11. Limitations

- Market value is a crowd estimate. The model predicts the next Transfermarkt valuation, not the true transfer price.
- Injuries, transfers, contract situations, managerial changes, breakout performances and wider market forces are not fully captured.
- No historical contract data was available. The contract fields in the Transfermarkt snapshot are current-only, so they were deliberately excluded.
- The dataset is small (1,666 rows, about 58 breakouts in 2020–2023), which limits what can be learned about extreme re-ratings.
- Only players who stay in the Premier League for consecutive seasons are included.
- For players under 26 the model is no better than assuming no change; its value is concentrated in older, more predictable players.
- The validation seasons were reused heavily during development.

## 12. Live prices and Europe percentiles (2026/27)

`scripts/update_live.py` prices every player now at a Premier League club (577 on 14 December 2026) and ranks his metrics against his position across Europe's top five leagues. The dashboard opens on "Worth the price tag?", which compares what each player's stats say with his market value.

| Estimate | What it uses | Players tested | MAE | Median miss | Within 20% |
|---|---|---|---|---|---|
| Predicted price today | value before the last Transfermarkt update, this season's matches, age, contract, fee, club | 529 | €2.42M | 7% | 86% |
| Old value left unchanged | baseline | 529 | €2.86M | 0% | 78% |
| Predicted price, only players whose value moved | | 254 | €3.23M | 10% | 77% |
| Old value, same players | baseline | 254 | €5.96M | 20% | 54% |
| Stats alone | no price, fee or club name; output over several seasons | 531 | €7.07M | 25% | 43% |

- **Test:** Transfermarkt's 14 October 2026 update, using only matches played before it. Cross-validated by player, so nobody is priced by a model that saw his own new value. It is one update, and the model settings were compared on the same update, so treat the figures as slightly optimistic.
- **About half of all values did not move** in that update, which is why the unchanged baseline looks strong overall.
- **Superstars and the stats-alone price:** it uses gradient boosting on this season, the last two seasons (league and Europe) and the Premier League career, plus a half-strength correction for squeezed extremes. The 57 players worth €60M+ come out at 85% of their real value on average (55% with this season's stats only).
- **Injured or benched:** `data/live/availability.csv` records who was injured, suspended or doubtful at each update (rebuilt from the source's history back to 5 October, then extended weekly). Playing time is measured only over games a player was available for. Players who had missed 30%+ of games through injury come out at 90% of their real value from stats alone. Absences before 5 October that cannot be tied to a known injury are marked unclear.
- **No earlier value** (45 players): a fallback model is used and the app labels the price as rough.
- **End of season:** trained on past autumn-to-summer changes. Backtest 2023-2025: MAE €4.58M against €5.47M for no change, better in each season. It is trained on players already established in the league, so it is less certain for newcomers.
- **Percentiles:** goals, assists, shots on target, saves, goals conceded and clean sheets are ranked against this season's top-five-league players (450+ minutes). The other metrics are ranked against full 2025/26 seasons (900+ minutes), the latest with that detail for all five leagues.
- **Track record:** every run adds that week's stats price, predicted price and market value to `data/live/gap_history.csv`. Saved weeks are never changed. After each big Transfermarkt update, the first list saved since the previous update is checked: did players whose stats price was 25%+ above their market value rise, and the reverse? Results appear on the home page. Nothing has been checked yet, so there is no evidence so far that gaps predict price moves.
- **Weekly update:** `.github/workflows/update-live.yml` re-runs everything on Wednesdays. If a source breaks, the tests fail and the previous numbers stay.

**Sources:** [pl-catalogue](https://github.com/oladeeayo/pl-catalogue) (non-commercial, attribution), [football-player-stats](https://github.com/vttoly/football-player-stats) (MIT), and [top5-football-dataset](https://github.com/m-mahadi/top5-football-dataset) for the anonymous per-90 figures in `data/live/` (research and educational use). Shirt numbers in `data/live/shirt_numbers.csv` come from premierleague.com squad pages, club websites and Wikipedia season pages (each row names its source and date); they are not refreshed by the weekly job. Shirts are simplified pixel kits in club colours, with no badges, sponsors or maker logos. Underlying rights stay with Transfermarkt, FBref, Opta, SofaScore, Understat and the Fantasy Premier League.

## 12b. Style drift: how a player's way of playing changes

The *Style drift* page shows how each current player's style has moved since 2020/21, and only calls a change real when luck and data differences cannot explain it. Built by `scripts/build_style.py`; this season is refreshed weekly.

- **Fingerprint:** 15 per-90 numbers per season (shots and xG without penalties, offsides, chances created, xA, accurate crosses, passes completed, pass accuracy, tackles, interceptions, clearances, recoveries, aerial and ground duels won, fouls). Each is a percentile against that season's Premier League outfield players with 900+ minutes (pro-rated this season), from the same source. Seasons abroad are ranked against the same Premier League players.
- **Sources:** Premier League site stats (Opta) 2020/21 to 2023/24, SofaScore 2024/25 and 2025/26 (all top-five leagues), Opta via pl-catalogue this season. Percentiles cancel most differences in how sources count.
- **Is a change real?** Each count is redrawn 300 times (Poisson; binomial for pass accuracy) to get a chance band for its percentile. A split-half check on this season's matches (odd vs even gameweeks) found real match-to-match swings 1.32 times the simulated variance, so all bands are widened by that. A count of zero or a few events gets a band of at least one more event, since a Poisson redraw of 0 is always 0. Where the source changes between seasons, the band adds the gap measured between two sources on the same 2024/25 matches. A number is a real change when it leaves its 95% band; a season-to-season change of style is real when at least 3 of the 15 are (luck alone: about 4%).
- **Styles:** k-means with 8 clusters on every Premier League fingerprint since 2020/21. Names are matched to centres by a fixed description of each style, so a refit cannot swap them. Players close to two centres are shown as such.

| Check | Result |
|---|---|
| Own next season is the closest of about 172 fingerprints | 38.8% (top 5: 70.7%; chance: 0.58%) |
| Same player, same 2024/25 matches, two sources | average gap 2.2 percentile points, against 33.9 between different players |
| Typical season-to-season change, and what chance alone gives | 13.4 and 12.0 points |
| Changes that pass the test: moved club vs stayed | 42.9% (119) vs 22.3% (556) |

Limits: event counts, not tracking data (no off-ball runs or pressing shape); dribbles are left out because this season's data lacks them; no possession adjustment, so part of a change can come from the team. `data/live/style_history.csv` keeps percentiles only, not SofaScore's own numbers. Players new to the league get earlier seasons only when the history is rebuilt (`python scripts/build_style.py --history`, which downloads the SofaScore data).

**Known issues in the official 60-feature dataset** (left as they are, because its results are locked): market-history features were joined on names, so 110 rows (41 players, including Rodri, Alisson, Ederson and Gabriel) have none, and all 129 goalkeeper rows are missing `minutes_played`.

## 13. Run locally

Python 3.13+ (results were produced with Python 3.14 and the exact versions in `requirements.txt`).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

streamlit run app.py              # dashboard
python -m pytest                  # data-integrity and dashboard tests
```

Reproducing the pipeline outputs (no step re-runs the 2024 test):

```bash
python scripts/generate_locked_rf_predictions.py   # rolling validation 2021-2023
python scripts/build_prediction_intervals.py       # empirical forecast ranges
python scripts/update_live.py                      # live prices and Europe percentiles (downloads data)
python scripts/build_style.py                      # style fingerprints and drift (after update_live)
python scripts/build_app_data.py                   # dashboard data (valuation history needs the raw DuckDB)
```

All paths are derived from each script's location. Scripts that read `data/raw/` need the raw data downloaded locally first.

## 14. Dashboard and deployment

The dashboard reads only the committed files in `data/app/` (built from the finalized outputs by `scripts/build_app_data.py`); it never trains or runs the model.

| Page | Shows |
|---|---|
| Worth the price tag? | stats price against market value for every regular player, the biggest gaps both ways, and the record of past gaps |
| Players now | any current player: predicted price, forecast, stats price, availability and Europe percentiles |
| How it works | data, method, accuracy, limits and how the project started |

The pages of the original season-ahead model (`forecast.py`, `performance.py`, `errors.py`, `method.py` in `transferlab_app/views/`) are kept and tested but no longer in the menu. To show one, add it to `pages` in `app.py`.

**Deploy to Streamlit Community Cloud**

1. Push the repository to GitHub (public, or private with Streamlit access). `data/raw/` is git-ignored and not needed by the app.
2. Go to [share.streamlit.io](https://share.streamlit.io), choose **Create app → Deploy a public app from GitHub**.
3. Select the repository and branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings**, choose **Python 3.13** (the pinned packages need Python 3.11+; 3.13 was tested).
5. Click **Deploy**. Dependencies install from `requirements.txt`; the theme comes from `.streamlit/config.toml`. No secrets are required.

## 15. Screenshots

| Worth the price tag? | Players now |
|---|---|
| ![Worth the price tag?](docs/screenshots/price_tags.png) | ![Players now](docs/screenshots/players.png) |

## Repository layout

```
app.py            Streamlit entry point
transferlab_app/  dashboard code (core.py + one module per page in views/)
data/app/         dashboard data built from the finalized outputs
data/processed/   committed modelling datasets, predictions and experiment results
data/raw/         raw sources (not committed)
reports/          audit and data-correction reports
scripts/          pipeline, audit and experiment scripts
tests/            lightweight data-integrity tests
```
