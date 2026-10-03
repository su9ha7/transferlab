import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

ROOT = f"{_REPO_ROOT}"

# Official input: season-specific positions from historical lineups
# (scripts/apply_season_positions.py, wide_neutral policy). The original
# snapshot-position dataset, market_acceleration_features_2020_2024.csv,
# is kept unchanged as an archived reference.
DATA_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "market_acceleration_features_2020_2024_season_position.csv"
)

OUTPUT_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "locked_rf_predictions_2021_2023.csv"
)

TARGET = "log_value_change"

VALIDATION_SEASONS = [2021, 2022, 2023]

RANDOM_STATE = 42


# ============================================================
# 41 ORIGINAL FEATURES
# ============================================================

BASE_FEATURES = [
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
]


# ============================================================
# 19 MARKET HISTORY / ACCELERATION FEATURES
# ============================================================

MARKET_FEATURES = [
    # 12-month market history
    "tm_mv_change_6m_pct",
    "tm_mv_change_12m_pct",
    "tm_mv_trend_12m",
    "tm_mv_volatility_12m",
    "tm_up_revisions_12m",
    "tm_down_revisions_12m",
    "tm_largest_up_revision_pct",
    "tm_largest_down_revision_pct",
    "tm_days_since_update",

    # 3/6-month acceleration
    "tm_mv_change_3m_pct",
    "tm_recent_6m_change_pct",
    "tm_previous_6m_change_pct",
    "tm_trend_recent_6m",
    "tm_trend_previous_6m",
    "tm_trend_acceleration",
    "tm_revisions_3m",
    "tm_largest_up_revision_3m",
    "tm_largest_down_revision_3m",
    "tm_last_revision_pct",
]


FEATURES = BASE_FEATURES + MARKET_FEATURES


# ============================================================
# RANDOM FOREST
# ============================================================

def make_rf():

    return RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("GENERATING LOCKED RF PREDICTIONS")
print("=" * 75)

print("\nLoading:")
print(DATA_PATH)

df = pd.read_csv(DATA_PATH)

print(f"\nDataset shape: {df.shape}")
print(f"Features: {len(FEATURES)}")


# ============================================================
# VALIDATE COLUMNS
# ============================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    raise ValueError(
        "\nMissing required features:\n"
        + "\n".join(missing_features)
    )


required_columns = [
    "season",
    TARGET,
    "current_market_value_eur",
    "next_market_value_eur"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


# ============================================================
# STORAGE
# ============================================================

all_predictions = []


# ============================================================
# LOCKED ROLLING VALIDATION
# ============================================================

for validation_season in VALIDATION_SEASONS:

    print("\n")
    print("=" * 75)
    print(
        f"VALIDATION SEASON: "
        f"{validation_season}"
    )
    print("=" * 75)

    # --------------------------------------------------------
    # Chronological split
    #
    # 2021 → train 2020
    # 2022 → train 2020-2021
    # 2023 → train 2020-2022
    #
    # 2024 is NEVER touched.
    # --------------------------------------------------------

    train = df[
        df["season"] < validation_season
    ].copy()

    valid = df[
        df["season"] == validation_season
    ].copy()

    print(f"\nTrain rows: {len(train)}")
    print(f"Validation rows: {len(valid)}")

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    X_train = train[FEATURES].copy()
    X_valid = valid[FEATURES].copy()

    y_train = train[TARGET].copy()

    # --------------------------------------------------------
    # Leakage-safe imputation
    # --------------------------------------------------------

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train_imp = imputer.fit_transform(
        X_train
    )

    X_valid_imp = imputer.transform(
        X_valid
    )

    # Sanity check
    if X_train_imp.shape[1] != 60:
        raise RuntimeError(
            f"Expected 60 training features, "
            f"got {X_train_imp.shape[1]}"
        )

    if X_valid_imp.shape[1] != 60:
        raise RuntimeError(
            f"Expected 60 validation features, "
            f"got {X_valid_imp.shape[1]}"
        )

    # --------------------------------------------------------
    # Train RF
    # --------------------------------------------------------

    print("\nTraining Random Forest...")

    model = make_rf()

    model.fit(
        X_train_imp,
        y_train
    )

    # --------------------------------------------------------
    # Predict log change
    # --------------------------------------------------------

    predicted_log_change = model.predict(
        X_valid_imp
    )

    # --------------------------------------------------------
    # Convert back to euro value
    # --------------------------------------------------------

    current_value = valid[
        "current_market_value_eur"
    ].values

    actual_next_value = valid[
        "next_market_value_eur"
    ].values

    predicted_next_value = (
        current_value
        * np.exp(predicted_log_change)
    )

    # --------------------------------------------------------
    # Errors
    # --------------------------------------------------------

    prediction_error = (
        actual_next_value
        - predicted_next_value
    )

    absolute_error = np.abs(
        prediction_error
    )

    percentage_error = (
        prediction_error
        / actual_next_value
        * 100
    )

    # --------------------------------------------------------
    # Build output rows
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({

        "season":
            validation_season,

        "player":
            valid["player_name"].values,

        "current_market_value_eur":
            current_value,

        "actual_next_market_value_eur":
            actual_next_value,

        "predicted_log_change":
            predicted_log_change,

        "predicted_next_market_value_eur":
            predicted_next_value,

        "prediction_error_eur":
            prediction_error,

        "absolute_error_eur":
            absolute_error,

        "percentage_error":
            percentage_error
    })

    # --------------------------------------------------------
    # Keep useful additional information if available
    # --------------------------------------------------------

    optional_columns = [
        "age",
        "position",
        "minutes_played",
        "appearances",
        "tm_mv_change_12m_pct",
        "tm_mv_change_6m_pct",
        "tm_mv_change_3m_pct",
        "tm_trend_acceleration",
        "mv_pct_within_position_season"
    ]

    for column in optional_columns:

        if column in valid.columns:

            prediction_df[column] = (
                valid[column].values
            )

    # --------------------------------------------------------
    # Print fold summary
    # --------------------------------------------------------

    mae = np.mean(
        absolute_error
    )

    rmse = np.sqrt(
        np.mean(
            prediction_error ** 2
        )
    )

    naive_error = np.abs(
        actual_next_value
        - current_value
    )

    naive_mae = np.mean(
        naive_error
    )

    improvement = (
        (naive_mae - mae)
        / naive_mae
        * 100
    )

    print("\nFold results:")

    print(
        f"  MAE:        €{mae:,.0f}"
    )

    print(
        f"  RMSE:       €{rmse:,.0f}"
    )

    print(
        f"  Naive MAE:  €{naive_mae:,.0f}"
    )

    print(
        f"  Improvement: {improvement:.2f}%"
    )

    all_predictions.append(
        prediction_df
    )


# ============================================================
# COMBINE
# ============================================================

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)


# ============================================================
# SORT
# ============================================================

predictions = predictions.sort_values(
    ["season", "absolute_error_eur"],
    ascending=[True, False]
).reset_index(drop=True)


# ============================================================
# FINAL SUMMARY
# ============================================================

overall_mae = predictions[
    "absolute_error_eur"
].mean()

overall_rmse = np.sqrt(
    np.mean(
        predictions[
            "prediction_error_eur"
        ] ** 2
    )
)

overall_naive_mae = np.mean(
    np.abs(
        predictions[
            "actual_next_market_value_eur"
        ]
        -
        predictions[
            "current_market_value_eur"
        ]
    )
)

overall_improvement = (
    (overall_naive_mae - overall_mae)
    / overall_naive_mae
    * 100
)


print("\n")
print("=" * 75)
print("LOCKED PREDICTION SUMMARY")
print("=" * 75)

print(
    f"\nRows:             "
    f"{len(predictions)}"
)

print(
    f"MAE:              "
    f"€{overall_mae:,.0f}"
)

print(
    f"RMSE:             "
    f"€{overall_rmse:,.0f}"
)

print(
    f"Naive MAE:        "
    f"€{overall_naive_mae:,.0f}"
)

print(
    f"Improvement:      "
    f"{overall_improvement:.2f}%"
)


# ============================================================
# SAVE
# ============================================================

predictions.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n")
print("=" * 75)
print("DONE")
print("=" * 75)

print(
    f"\nSaved locked predictions to:"
)

print(
    OUTPUT_PATH
)