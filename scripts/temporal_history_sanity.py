import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(f"{_REPO_ROOT}")

INPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)

OUTPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "temporal_history_sanity_results.csv"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42
MINUTES_THRESHOLD = 450
VALIDATION_SEASONS = [2021, 2022, 2023]


# ============================================================
# BASE FEATURES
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
# LOAD
# ============================================================

print("=" * 75)
print("TEMPORAL HISTORY SANITY CHECK")
print("=" * 75)

df = pd.read_csv(INPUT)

print(f"\nDataset shape: {df.shape}")


# ============================================================
# CHECK COLUMNS
# ============================================================

required = [
    "player_name",
    "season",
    "current_market_value_eur",
    "next_market_value_eur",
    "log_value_change",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:

    print("\n❌ Missing required columns:")

    for c in missing:
        print("   ", c)

    raise SystemExit


missing_base = [
    c
    for c in BASE_FEATURES
    if c not in df.columns
]

if missing_base:

    print("\n❌ Missing base features:")

    for c in missing_base:
        print("   ", c)

    raise SystemExit


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    ["player_name", "season"]
).reset_index(drop=True)


# ============================================================
# TEMPORAL HISTORY
# ============================================================

print("\nCreating strictly consecutive-season history...")


# ------------------------------------------------------------
# Previous season
# ------------------------------------------------------------

df["previous_season"] = (
    df.groupby("player_name")["season"]
    .shift(1)
)


# ------------------------------------------------------------
# IMPORTANT:
#
# Only accept history if the previous row is exactly
# one season before the current season.
# ------------------------------------------------------------

df["has_previous_season"] = (
    df["previous_season"]
    == df["season"] - 1
).astype(int)


# ------------------------------------------------------------
# Previous values
# ------------------------------------------------------------

df["previous_market_value_raw"] = (
    df.groupby("player_name")
    ["current_market_value_eur"]
    .shift(1)
)

df["previous_minutes_raw"] = (
    df.groupby("player_name")
    ["minutes_played"]
    .shift(1)
)

df["previous_appearances_raw"] = (
    df.groupby("player_name")
    ["appearances"]
    .shift(1)
)

df["previous_xg90_raw"] = (
    df.groupby("player_name")
    ["expected_goals_per_90"]
    .shift(1)
)

df["previous_assists90_raw"] = (
    df.groupby("player_name")
    ["assists_per_90"]
    .shift(1)
)

df["previous_xa90_raw"] = (
    df.groupby("player_name")
    ["expected_assists_per_90"]
    .shift(1)
)


# ============================================================
# NULL OUT NON-CONSECUTIVE HISTORY
# ============================================================

history_columns = [
    "previous_market_value_raw",
    "previous_minutes_raw",
    "previous_appearances_raw",
    "previous_xg90_raw",
    "previous_assists90_raw",
    "previous_xa90_raw",
]

for c in history_columns:

    df.loc[
        df["has_previous_season"] == 0,
        c
    ] = np.nan


# ============================================================
# HISTORY FEATURES
# ============================================================


# ------------------------------------------------------------
# Previous market value
# ------------------------------------------------------------

df["previous_market_value"] = (
    df["previous_market_value_raw"]
)


# ------------------------------------------------------------
# Minutes growth
# ------------------------------------------------------------

df["minutes_growth_1y"] = (
    df["minutes_played"]
    - df["previous_minutes_raw"]
)


# ------------------------------------------------------------
# Appearance growth
# ------------------------------------------------------------

df["appearances_growth_1y"] = (
    df["appearances"]
    - df["previous_appearances_raw"]
)


# ------------------------------------------------------------
# Performance growth
# ------------------------------------------------------------

df["expected_goals_per_90_growth_1y"] = (
    df["expected_goals_per_90"]
    - df["previous_xg90_raw"]
)

df["assists_per_90_growth_1y"] = (
    df["assists_per_90"]
    - df["previous_assists90_raw"]
)

df["expected_assists_per_90_growth_1y"] = (
    df["expected_assists_per_90"]
    - df["previous_xa90_raw"]
)


# ------------------------------------------------------------
# 2-year market history
# ------------------------------------------------------------

df["previous_previous_season"] = (
    df.groupby("player_name")["season"]
    .shift(2)
)

df["previous_previous_market_value"] = (
    df.groupby("player_name")
    ["current_market_value_eur"]
    .shift(2)
)

has_two_year_history = (
    (df["previous_previous_season"] == df["season"] - 2)
    & (df["has_previous_season"] == 1)
)

df["has_2y_history"] = (
    has_two_year_history.astype(int)
)

df.loc[
    df["has_2y_history"] == 0,
    "previous_previous_market_value"
] = np.nan


df["mv_growth_2y"] = (
    df["current_market_value_eur"]
    / df["previous_previous_market_value"]
    - 1
)


# ============================================================
# PERFORMANCE HISTORY FLAG
# ============================================================

df["has_previous_performance"] = (
    df[
        [
            "previous_xg90_raw",
            "previous_assists90_raw",
            "previous_xa90_raw",
        ]
    ]
    .notna()
    .any(axis=1)
    .astype(int)
)


# ============================================================
# FEATURE GROUPS
# ============================================================

HISTORY_FEATURES = [
    "minutes_growth_1y",
    "appearances_growth_1y",
    "mv_growth_2y",
    "expected_goals_per_90_growth_1y",
    "assists_per_90_growth_1y",
    "expected_assists_per_90_growth_1y",
]

HISTORY_FLAGS = [
    "has_previous_season",
    "has_previous_performance",
    "has_2y_history",
]


# ============================================================
# 450-MINUTE RULE
# ============================================================

PER90_FEATURES = [
    c
    for c in BASE_FEATURES
    if "_per_90" in c
]

for c in PER90_FEATURES:

    df.loc[
        df["minutes_played"] < MINUTES_THRESHOLD,
        c
    ] = np.nan


# ============================================================
# FEATURE SETS
# ============================================================

FEATURE_SETS = {

    "BASE": BASE_FEATURES,

    "BASE_PLUS_CLEAN_HISTORY": (
        BASE_FEATURES
        + HISTORY_FEATURES
    ),

    "BASE_PLUS_HISTORY_FLAGS": (
        BASE_FEATURES
        + HISTORY_FEATURES
        + HISTORY_FLAGS
    ),
}


# ============================================================
# HISTORY COVERAGE REPORT
# ============================================================

print("\n" + "=" * 75)
print("TEMPORAL HISTORY COVERAGE")
print("=" * 75)

coverage_features = (
    HISTORY_FEATURES
    + HISTORY_FLAGS
)

for feature in coverage_features:

    coverage = (
        df[feature]
        .notna()
        .mean()
        * 100
    )

    print(
        f"{feature:<40} "
        f"{coverage:6.2f}%"
    )


print("\nBy season:")

for feature in coverage_features:

    print(f"\n{feature}")

    coverage = (
        df.groupby("season")[feature]
        .apply(
            lambda x:
            x.notna().mean() * 100
        )
    )

    print(
        coverage
        .round(2)
        .to_string()
    )


# ============================================================
# MODEL
# ============================================================

def train_model(X_train, y_train):

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = (
        imputer.fit_transform(X_train)
    )

    model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train_imp,
        y_train
    )

    return model, imputer


# ============================================================
# ROLLING VALIDATION
# ============================================================

all_results = []


for feature_set_name, features in FEATURE_SETS.items():

    print("\n" + "=" * 75)
    print(feature_set_name)
    print("=" * 75)

    fold_results = []

    for validation_season in VALIDATION_SEASONS:

        train = df[
            df["season"] < validation_season
        ].copy()

        valid = df[
            df["season"] == validation_season
        ].copy()

        train = train[
            train["log_value_change"].notna()
        ]

        valid = valid[
            valid["log_value_change"].notna()
        ]

        X_train = train[features]
        y_train = train["log_value_change"]

        X_valid = valid[features]

        model, imputer = train_model(
            X_train,
            y_train
        )

        X_valid_imp = (
            imputer.transform(X_valid)
        )

        pred_log_change = (
            model.predict(X_valid_imp)
        )

        predicted_value = (
            valid["current_market_value_eur"].values
            * np.exp(pred_log_change)
        )

        actual_value = (
            valid["next_market_value_eur"].values
        )

        baseline_value = (
            valid["current_market_value_eur"].values
        )

        mae = mean_absolute_error(
            actual_value,
            predicted_value
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_value,
                predicted_value
            )
        )

        baseline_mae = (
            mean_absolute_error(
                actual_value,
                baseline_value
            )
        )

        improvement = (
            (baseline_mae - mae)
            / baseline_mae
            * 100
        )

        fold_results.append({
            "feature_set": feature_set_name,
            "season": validation_season,
            "mae": mae,
            "rmse": rmse,
            "baseline_mae": baseline_mae,
            "improvement_pct": improvement,
        })

        print(
            f"{validation_season}: "
            f"MAE €{mae:,.0f} | "
            f"RMSE €{rmse:,.0f} | "
            f"Improvement {improvement:.2f}%"
        )

    mean_mae = np.mean(
        [x["mae"] for x in fold_results]
    )

    mean_rmse = np.mean(
        [x["rmse"] for x in fold_results]
    )

    mean_baseline = np.mean(
        [x["baseline_mae"] for x in fold_results]
    )

    mean_improvement = (
        (mean_baseline - mean_mae)
        / mean_baseline
        * 100
    )

    print("\nMEAN:")
    print(
        f"MAE €{mean_mae:,.0f}"
    )

    print(
        f"RMSE €{mean_rmse:,.0f}"
    )

    print(
        f"Improvement {mean_improvement:.2f}%"
    )

    all_results.extend(
        fold_results
    )


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    OUTPUT,
    index=False
)

summary = (
    results_df
    .groupby("feature_set")
    .agg(
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_baseline_mae=(
            "baseline_mae",
            "mean"
        ),
        mean_improvement_pct=(
            "improvement_pct",
            "mean"
        ),
    )
    .sort_values("mean_mae")
)


print("\n" + "=" * 75)
print("FINAL SUMMARY")
print("=" * 75)

print(
    summary.to_string(
        formatters={
            "mean_mae":
                lambda x: f"€{x:,.0f}",
            "mean_rmse":
                lambda x: f"€{x:,.0f}",
            "mean_baseline_mae":
                lambda x: f"€{x:,.0f}",
            "mean_improvement_pct":
                lambda x: f"{x:.2f}%",
        }
    )
)


print("\n" + "=" * 75)
print("DONE")
print("=" * 75)

print("\nResults saved to:")
print(OUTPUT)

print("\n2024 was NOT used.")