# Position correction: rolling-validation comparison

Same methodology for both versions as `scripts/generate_locked_rf_predictions.py`: 60 features, `log_value_change` target, folds 2021/2022/2023 (train on all earlier seasons), median imputation fit on the training fold (`keep_empty_features=True`), `RandomForestRegressor(n_estimators=500, max_features=0.5, min_samples_leaf=10, random_state=42, n_jobs=-1)`. The official script does not apply the 450-minute rule, so neither version does here. **2024 was excluded at load time and not evaluated.**

## Reproduction check (original dataset vs official prediction file)

| Season | Re-run MAE | Official file MAE |
|---|---|---|
| 2021 | €6,580,938 | €6,580,938 |
| 2022 | €5,844,351 | €5,844,351 |
| 2023 | €6,357,779 | €6,357,779 |

Reproduced: **yes** - fold MAEs match the official file to the euro (scikit-learn 1.9.1 on Linux). Both versions below were run in this same environment.

## 1. Dataset shapes

| Version | Rows | Columns |
|---|---|---|
| original | 1666 | 68 |
| corrected | 1666 | 70 |

Extra columns in corrected (traceability only, not model features): position_snapshot, position_source.

## 2. Feature differences (all seasons, 2020-2024)

24 of 60 model features differ in at least one row; the other 36 are identical.

| Feature | Rows changed |
|---|---|
| mv_pct_within_position_season | 1447 |
| pos_Midfield | 73 |
| midfield_passes_per_90 | 71 |
| midfield_recoveries_per_90 | 71 |
| midfield_ground_duels_won_per_90 | 71 |
| midfield_ground_duels_per_90 | 71 |
| midfield_key_passes_per_90 | 70 |
| midfield_tackles_won_per_90 | 67 |
| pos_Attack | 59 |
| attack_touches_box_per_90 | 57 |
| attack_shots_per_90 | 56 |
| attack_shots_on_target_per_90 | 56 |
| attack_successful_dribbles_per_90 | 56 |
| attack_unsuccessful_dribbles_per_90 | 56 |
| midfield_through_balls_per_90 | 56 |
| pos_Defender | 20 |
| defender_clearances_per_90 | 20 |
| defender_ground_duels_won_per_90 | 20 |
| defender_ground_duels_per_90 | 20 |
| defender_passes_per_90 | 20 |
| defender_tackles_won_per_90 | 19 |
| defender_interceptions_per_90 | 19 |
| defender_aerial_duels_per_90 | 19 |
| defender_aerial_duels_won_per_90 | 18 |

## 3. Changed player-seasons

- All seasons: **76** of 1666 change position.
- In the 2021-2023 validation folds: **42** of 997.
- In training-only season 2020: 14; in locked 2024 (not evaluated): 20.

## 4-6. Rolling validation results

| Season | MAE original | MAE corrected | Difference | Naive MAE | Improvement vs naive (orig → corr) |
|---|---|---|---|---|---|
| 2021 | €6,580,938 | €6,587,901 | €6,963 (+0.11%) | €7,504,984 | 12.31% → 12.22% |
| 2022 | €5,844,351 | €5,863,223 | €18,871 (+0.32%) | €6,199,701 | 5.73% → 5.43% |
| 2023 | €6,357,779 | €6,355,444 | €-2,335 (-0.04%) | €7,607,478 | 16.43% → 16.46% |
| mean_of_folds | €6,261,023 | €6,268,856 | €7,833 (+0.13%) | €7,104,055 | 11.87% → 11.76% |
| pooled | €6,257,113 | €6,264,897 | €7,784 (+0.12%) | €7,101,454 | 11.89% → 11.78% |

Negative difference = corrected dataset has lower error.

## 7. Other metrics

| Season | RMSE original | RMSE corrected | Median AE original | Median AE corrected | Log-MAE original | Log-MAE corrected |
|---|---|---|---|---|---|---|
| 2021 | €10,659,926 | €10,653,544 | €3,899,181 | €3,839,910 | 0.3519 | 0.3524 |
| 2022 | €9,692,186 | €9,756,815 | €3,363,347 | €3,157,629 | 0.2603 | 0.2598 |
| 2023 | €10,093,135 | €9,981,121 | €3,864,645 | €3,860,954 | 0.2631 | 0.2640 |
| mean_of_folds | €10,148,416 | €10,130,494 | €3,709,058 | €3,619,497 | 0.2918 | 0.2921 |

**MAE by segment (validation rows, pooled 2021-2023):**

| Segment | Rows | MAE original | MAE corrected | Difference |
|---|---|---|---|---|
| position changed | 42 | €9,125,348 | €8,934,152 | €-191,195 |
| position unchanged | 955 | €6,130,971 | €6,147,505 | €16,535 |
| corrected position = Attack | 281 | €8,304,773 | €8,309,820 | €5,047 |
| corrected position = Midfield | 277 | €7,656,339 | €7,669,660 | €13,321 |
| corrected position = Defender | 362 | €4,266,078 | €4,275,066 | €8,988 |
| corrected position = Goalkeeper | 77 | €3,111,355 | €3,103,548 | €-7,807 |

**Player-cluster bootstrap** of the mean-of-folds MAE difference (corrected − original, 2000 resamples): €7,833, 95% interval [€-15,850, €30,771].

**Prediction movement:** median absolute change in a player's forecast €85,838; 90th percentile €528,292; rows whose forecast moved by more than €1M: 34 of 997.

Context: the earlier seed-stability check (41-feature model) found mean MAE varying by about €30k across random seeds, so differences of that size are within model noise.