import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

BASE = f"{_REPO_ROOT}"

PER90_PATH = (
    BASE +
    "/data/processed/ml_ready_dataset_per90_enriched.csv"
)

CONTEXT_PATH = (
    BASE +
    "/data/processed/claude_style_features_context.csv"
)

OUTPUT_PATH = (
    BASE +
    "/data/processed/final_2024_test_predictions.csv"
)


# ============================================================
# CONFIG
# ============================================================

MINUTES_THRESHOLD = 450

N_ESTIMATORS = 500
MAX_FEATURES = 0.5
MIN_SAMPLES_LEAF = 10


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("FINAL LOCKED 2024-25 TEST")
print("=" * 70)

per90 = pd.read_csv(PER90_PATH)
context = pd.read_csv(CONTEXT_PATH)

per90["season"] = per90["season"].astype(int)
context["season"] = context["season"].astype(int)

print(f"\nPer90 dataset: {per90.shape}")
print(f"Context dataset: {context.shape}")


# ============================================================
# MERGE
# ============================================================

df = context.merge(
    per90,
    on=["player_name", "season"],
    how="left",
    suffixes=("", "_per90source")
)

print(f"Merged dataset: {df.shape}")


# ============================================================
# E2 EFFICIENCY FEATURES
# ============================================================

print("\nCreating E2 efficiency features...")


# Attack: shot accuracy
df["att_shot_accuracy_pct"] = np.where(
    df["pl_totalShots"] >= 10,
    df["pl_shotsOnTargetIncGoals"]
    / df["pl_totalShots"],
    np.nan
)


# Attack: finishing delta per 90
df["att_finishing_delta_per_90"] = np.where(
    df["pl_timePlayed"] >= 450,
    (
        df["pl_goals"]
        - df["pl_expectedGoals"]
    )
    /
    (df["pl_timePlayed"] / 90),
    np.nan
)


# Attack: dribble success
dribble_attempts = (
    df["pl_successfulDribbles"]
    +
    df["pl_unsuccessfulDribbles"]
)

df["att_dribble_success_pct"] = np.where(
    dribble_attempts >= 15,
    df["pl_successfulDribbles"]
    / dribble_attempts,
    np.nan
)


# Midfield: ground duel win %
df["mid_ground_duel_win_pct"] = np.where(
    df["pl_groundDuels"] >= 30,
    df["pl_groundDuelsWon"]
    / df["pl_groundDuels"],
    np.nan
)


# Defender: aerial duel win %
df["def_aerial_win_pct"] = np.where(
    df["pl_aerialDuels"] >= 20,
    df["pl_aerialDuelsWon"]
    / df["pl_aerialDuels"],
    np.nan
)


# ============================================================
# FINAL 46 FEATURES
# ============================================================

FEATURES = [

    # Universal
    "current_market_value_eur",
    "age",
    "average_league_position",
    "minutes_played",
    "appearances",
    "assists_per_90",
    "expected_goals_per_90",
    "expected_assists_per_90",

    # Position
    "pos_Attack",
    "pos_Midfield",
    "pos_Defender",
    "pos_Goalkeeper",

    # Attack
    "attack_shots_per_90",
    "attack_shots_on_target_per_90",
    "attack_touches_box_per_90",
    "attack_successful_dribbles_per_90",
    "attack_unsuccessful_dribbles_per_90",

    # Midfield
    "midfield_key_passes_per_90",
    "midfield_through_balls_per_90",
    "midfield_passes_per_90",
    "midfield_recoveries_per_90",
    "midfield_tackles_won_per_90",
    "midfield_ground_duels_won_per_90",
    "midfield_ground_duels_per_90",

    # Defender
    "defender_tackles_won_per_90",
    "defender_interceptions_per_90",
    "defender_clearances_per_90",
    "defender_aerial_duels_won_per_90",
    "defender_aerial_duels_per_90",
    "defender_ground_duels_won_per_90",
    "defender_ground_duels_per_90",
    "defender_passes_per_90",

    # Goalkeeper
    "goalkeeper_saves_per_90",
    "goalkeeper_goals_prevented_per_90",
    "goalkeeper_clean_sheet_pct",
    "goalkeeper_high_claims_per_90",
    "goalkeeper_punches_per_90",
    "goalkeeper_long_ball_accuracy",

    # Context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",

    # E2 efficiency
    "att_shot_accuracy_pct",
    "att_finishing_delta_per_90",
    "att_dribble_success_pct",
    "mid_ground_duel_win_pct",
    "def_aerial_win_pct",
]


print(f"\nFinal feature count: {len(FEATURES)}")


# ============================================================
# TARGET
# ============================================================

df["log_value_change"] = (
    np.log(df["next_market_value_eur"])
    -
    np.log(df["current_market_value_eur"])
)


# ============================================================
# 450-MINUTE RULE
# ============================================================

PER90_FEATURES = [
    col
    for col in FEATURES
    if "_per_90" in col
]


def apply_450_rule(data):

    data = data.copy()

    low_minutes = (
        data["minutes_played"]
        < MINUTES_THRESHOLD
    )

    for col in PER90_FEATURES:

        data.loc[
            low_minutes,
            col
        ] = np.nan

    return data


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

train = df[
    df["season"].isin([2020, 2021, 2022, 2023])
].copy()

test = df[
    df["season"] == 2024
].copy()

train = apply_450_rule(train)
test = apply_450_rule(test)

print("\n")
print("=" * 70)
print("LOCKED SPLIT")
print("=" * 70)

print(
    f"Training seasons: 2020-2023"
)

print(
    f"Training rows: {len(train)}"
)

print(
    f"Test season: 2024"
)

print(
    f"Test rows: {len(test)}"
)


# ============================================================
# FEATURES
# ============================================================

X_train = train[FEATURES].copy()
X_test = test[FEATURES].copy()

y_train = train["log_value_change"].copy()


# ============================================================
# TRAIN-ONLY MEDIAN IMPUTATION
# ============================================================

medians = X_train.median()

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

X_train = X_train.fillna(0)
X_test = X_test.fillna(0)


# ============================================================
# FINAL RANDOM FOREST
# ============================================================

print("\nTraining final Random Forest...")

model = RandomForestRegressor(
    n_estimators=N_ESTIMATORS,
    max_features=MAX_FEATURES,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)


# ============================================================
# PREDICTION
# ============================================================

predicted_log_change = model.predict(
    X_test
)

current_value = (
    test["current_market_value_eur"]
    .values
)

actual_value = (
    test["next_market_value_eur"]
    .values
)

predicted_value = (
    current_value
    *
    np.exp(predicted_log_change)
)

predicted_value = np.maximum(
    predicted_value,
    0
)


# ============================================================
# METRICS
# ============================================================

model_mae = mean_absolute_error(
    actual_value,
    predicted_value
)

model_rmse = np.sqrt(
    mean_squared_error(
        actual_value,
        predicted_value
    )
)


# ============================================================
# CURRENT VALUE BASELINE
# ============================================================

baseline_mae = mean_absolute_error(
    actual_value,
    current_value
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        actual_value,
        current_value
    )
)


improvement_mae = (
    (baseline_mae - model_mae)
    /
    baseline_mae
    *
    100
)


improvement_rmse = (
    (baseline_rmse - model_rmse)
    /
    baseline_rmse
    *
    100
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("FINAL 2024-25 TEST RESULTS")
print("=" * 70)

print(
    f"\nModel MAE:     €{model_mae:,.2f}"
)

print(
    f"Baseline MAE:  €{baseline_mae:,.2f}"
)

print(
    f"MAE improvement: {improvement_mae:.2f}%"
)

print(
    f"\nModel RMSE:    €{model_rmse:,.2f}"
)

print(
    f"Baseline RMSE: €{baseline_rmse:,.2f}"
)

print(
    f"RMSE improvement: {improvement_rmse:.2f}%"
)


# ============================================================
# PREDICTION FILE
# ============================================================

predictions = test[
    [
        "player_name",
        "season",
        "position",
        "current_market_value_eur",
        "next_market_value_eur"
    ]
].copy()

predictions[
    "predicted_next_market_value_eur"
] = predicted_value

predictions[
    "absolute_error_eur"
] = np.abs(
    actual_value
    -
    predicted_value
)

predictions[
    "baseline_absolute_error_eur"
] = np.abs(
    actual_value
    -
    current_value
)


predictions = predictions.sort_values(
    "absolute_error_eur",
    ascending=False
)


predictions.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# TOP ERRORS
# ============================================================

print("\n")
print("=" * 70)
print("TOP 15 MODEL ERRORS")
print("=" * 70)

display_cols = [
    "player_name",
    "position",
    "current_market_value_eur",
    "next_market_value_eur",
    "predicted_next_market_value_eur",
    "absolute_error_eur"
]

print(
    predictions[
        display_cols
    ]
    .head(15)
    .to_string(index=False)
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_path = (
    BASE +
    "/data/processed/final_model_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "FINAL TRANSFER VALUE MODEL\n"
    )

    f.write(
        "==========================\n\n"
    )

    f.write(
        f"Features: {len(FEATURES)}\n"
    )

    f.write(
        "Model: Random Forest\n"
    )

    f.write(
        "Target: log(next/current market value)\n"
    )

    f.write(
        "Training: 2020-2023\n"
    )

    f.write(
        "Test: 2024\n"
    )

    f.write(
        f"Model MAE: €{model_mae:,.2f}\n"
    )

    f.write(
        f"Baseline MAE: €{baseline_mae:,.2f}\n"
    )

    f.write(
        f"MAE improvement: {improvement_mae:.2f}%\n"
    )

    f.write(
        f"Model RMSE: €{model_rmse:,.2f}\n"
    )

    f.write(
        f"Baseline RMSE: €{baseline_rmse:,.2f}\n"
    )

    f.write(
        f"RMSE improvement: {improvement_rmse:.2f}%\n"
    )


print("\n")
print("=" * 70)
print("DONE")
print("=" * 70)

print(
    "\nPredictions saved to:"
)

print(OUTPUT_PATH)

print(
    "\nSummary saved to:"
)

print(summary_path)

print(
    "\n2024 test was used ONLY for this final evaluation."
)