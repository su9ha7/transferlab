import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

DATA_PATH = f"{_REPO_ROOT}/data/processed/claude_style_features_context.csv"

N_ESTIMATORS = 500
MAX_FEATURES = 0.5
MIN_SAMPLES_LEAF = 10
MINUTES_THRESHOLD = 450

TARGET = "log_value_change"


# ============================================================
# FEATURES
# ============================================================

BASE_FEATURES = [
    "current_market_value_eur",
    "age",
    "average_league_position",
    "minutes_played",
    "appearances",
    "assists_per_90",
    "expected_goals_per_90",
    "expected_assists_per_90",

    "pos_Attack",
    "pos_Midfield",
    "pos_Defender",
    "pos_Goalkeeper",

    "attack_shots_per_90",
    "attack_shots_on_target_per_90",
    "attack_touches_box_per_90",
    "attack_successful_dribbles_per_90",
    "attack_unsuccessful_dribbles_per_90",

    "midfield_key_passes_per_90",
    "midfield_through_balls_per_90",
    "midfield_passes_per_90",
    "midfield_recoveries_per_90",
    "midfield_tackles_won_per_90",
    "midfield_ground_duels_won_per_90",
    "midfield_ground_duels_per_90",

    "defender_tackles_won_per_90",
    "defender_interceptions_per_90",
    "defender_clearances_per_90",
    "defender_aerial_duels_won_per_90",
    "defender_aerial_duels_per_90",
    "defender_ground_duels_won_per_90",
    "defender_ground_duels_per_90",
    "defender_passes_per_90",

    "goalkeeper_saves_per_90",
    "goalkeeper_goals_prevented_per_90",
    "goalkeeper_clean_sheet_pct",
    "goalkeeper_high_claims_per_90",
    "goalkeeper_punches_per_90",
    "goalkeeper_long_ball_accuracy",

    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("ROLLING VALIDATION")
print("=" * 70)

print(f"Dataset shape: {df.shape}")

# Season is stored as 2020, 2021, 2022, 2023, 2024
df["season"] = df["season"].astype(int)

print("\nAvailable seasons:")
print(sorted(df["season"].unique()))


# ============================================================
# has_prev_mv
# ============================================================

df["has_prev_mv"] = df["mv_change_1y_pct"].notna().astype(int)

print("\nPrevious market value availability:")
print(df["has_prev_mv"].value_counts().sort_index())


# ============================================================
# PER-90 FEATURES
# ============================================================

PER90_FEATURES = [
    col for col in BASE_FEATURES
    if "_per_90" in col
]


def apply_low_minute_rule(data):

    data = data.copy()

    low_minutes = data["minutes_played"] < MINUTES_THRESHOLD

    for col in PER90_FEATURES:

        if col in data.columns:
            data.loc[low_minutes, col] = np.nan

    return data


# ============================================================
# RUN ONE FOLD
# ============================================================

def run_fold(train_seasons, validation_season, use_prev_flag):

    train = df[df["season"].isin(train_seasons)].copy()
    val = df[df["season"] == validation_season].copy()

    print(
        f"\nFold:"
        f"\n  Train: {train_seasons}"
        f"\n  Validation: {validation_season}"
        f"\n  Train rows: {len(train)}"
        f"\n  Validation rows: {len(val)}"
    )

    if len(train) == 0:
        raise ValueError(
            f"No training rows found for {train_seasons}"
        )

    if len(val) == 0:
        raise ValueError(
            f"No validation rows found for {validation_season}"
        )

    # Apply 450-minute stability rule
    train = apply_low_minute_rule(train)
    val = apply_low_minute_rule(val)

    # Choose features
    if use_prev_flag:
        features = BASE_FEATURES + ["has_prev_mv"]
    else:
        features = BASE_FEATURES.copy()

    X_train = train[features].copy()
    X_val = val[features].copy()

    y_train = train[TARGET].copy()

    # ========================================================
    # TRAIN-ONLY MEDIAN IMPUTATION
    # ========================================================

    train_medians = X_train.median(numeric_only=True)

    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)

    X_train = X_train.fillna(0)
    X_val = X_val.fillna(0)

    # ========================================================
    # RANDOM FOREST
    # ========================================================

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Predict log change
    pred_log_change = model.predict(X_val)

    # ========================================================
    # CONVERT BACK TO MARKET VALUE
    # ========================================================

    current_value = val["current_market_value_eur"].values
    actual_next_value = val["next_market_value_eur"].values

    predicted_next_value = (
        current_value * np.exp(pred_log_change)
    )

    predicted_next_value = np.maximum(
        predicted_next_value,
        0
    )

    # ========================================================
    # MODEL METRICS
    # ========================================================

    model_mae = mean_absolute_error(
        actual_next_value,
        predicted_next_value
    )

    model_rmse = np.sqrt(
        mean_squared_error(
            actual_next_value,
            predicted_next_value
        )
    )

    # ========================================================
    # CURRENT VALUE BASELINE
    # ========================================================

    baseline_pred = current_value

    baseline_mae = mean_absolute_error(
        actual_next_value,
        baseline_pred
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            actual_next_value,
            baseline_pred
        )
    )

    improvement = (
        (baseline_mae - model_mae)
        / baseline_mae
        * 100
    )

    return {
        "train_seasons": " + ".join(
            map(str, train_seasons)
        ),
        "validation_season": validation_season,
        "train_rows": len(train),
        "validation_rows": len(val),
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "improvement_pct": improvement,
    }


# ============================================================
# ROLLING FOLDS
# ============================================================
#
# Fold 1:
# Train 2020 -> Validate 2021
#
# Fold 2:
# Train 2020 + 2021 -> Validate 2022
#
# Fold 3:
# Train 2020 + 2021 + 2022 -> Validate 2023
#
# 2024 remains untouched.
# ============================================================

folds = [
    ([2020], 2021),
    ([2020, 2021], 2022),
    ([2020, 2021, 2022], 2023),
]


results = []


# ============================================================
# EXPERIMENT 1
# ============================================================

print("\n")
print("=" * 70)
print("EXPERIMENT 1: CURRENT MODEL")
print("41 features + 450-minute stability rule")
print("=" * 70)

for train_seasons, val_season in folds:

    result = run_fold(
        train_seasons,
        val_season,
        use_prev_flag=False
    )

    result["experiment"] = "Current model"

    results.append(result)

    print(
        f"\nModel MAE: €{result['model_mae']:,.0f}"
        f"\nBaseline MAE: €{result['baseline_mae']:,.0f}"
        f"\nImprovement: {result['improvement_pct']:.2f}%"
    )


# ============================================================
# EXPERIMENT 2
# ============================================================

print("\n")
print("=" * 70)
print("EXPERIMENT 2: + has_prev_mv")
print("42 features + 450-minute stability rule")
print("=" * 70)

for train_seasons, val_season in folds:

    result = run_fold(
        train_seasons,
        val_season,
        use_prev_flag=True
    )

    result["experiment"] = "Current model + has_prev_mv"

    results.append(result)

    print(
        f"\nModel MAE: €{result['model_mae']:,.0f}"
        f"\nBaseline MAE: €{result['baseline_mae']:,.0f}"
        f"\nImprovement: {result['improvement_pct']:.2f}%"
    )


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 70)
print("ROLLING VALIDATION SUMMARY")
print("=" * 70)

print(
    results_df[
        [
            "experiment",
            "validation_season",
            "model_mae",
            "baseline_mae",
            "improvement_pct",
        ]
    ].to_string(index=False)
)


# ============================================================
# MEAN ACROSS FOLDS
# ============================================================

summary = (
    results_df
    .groupby("experiment")
    .agg(
        mean_model_mae=("model_mae", "mean"),
        mean_baseline_mae=("baseline_mae", "mean"),
        mean_improvement_pct=("improvement_pct", "mean"),
    )
    .reset_index()
)

print("\n")
print("=" * 70)
print("MEAN ACROSS 3 VALIDATION FOLDS")
print("=" * 70)

print(summary.to_string(index=False))


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_PATH = (
    f"{_REPO_ROOT}"
    "/data/processed/rolling_validation_results.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved results to:")
print(OUTPUT_PATH)

print("\n2024-25 TEST SET WAS NOT USED.")