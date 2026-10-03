import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

BASE = f"{_REPO_ROOT}/data/processed"

SOURCE_FILE = BASE + "/ml_ready_dataset_per90_enriched.csv"
CONTEXT_FILE = BASE + "/claude_style_features_context.csv"

OUTPUT_FILE = BASE + "/market_trajectory_results.csv"


# ============================================================
# LOAD DATA
# ============================================================

source = pd.read_csv(SOURCE_FILE)
context = pd.read_csv(CONTEXT_FILE)

print("Source shape:", source.shape)
print("Context shape:", context.shape)


# ============================================================
# BUILD TRAJECTORY FEATURES
# ============================================================

# We use ONLY historical/current market values.
# No next-season information is used here.

df = context.copy()

df["season_num"] = (
    df["season"]
    .str[:4]
    .astype(int)
)

df = df.sort_values(
    ["player_name", "season_num"]
).reset_index(drop=True)


# Previous season's current market value
df["previous_market_value"] = (
    df.groupby("player_name")["current_market_value_eur"]
    .shift(1)
)


# Current 1-year market-value change
df["mv_change_1y_pct"] = np.where(
    df["previous_market_value"].notna()
    & (df["previous_market_value"] > 0),
    (
        df["current_market_value_eur"]
        - df["previous_market_value"]
    )
    / df["previous_market_value"],
    np.nan
)


# Previous season's 1-year market-value change
df["previous_mv_change_1y_pct"] = (
    df.groupby("player_name")["mv_change_1y_pct"]
    .shift(1)
)


# Change in the direction/magnitude of the market-value trend
df["mv_change_acceleration"] = (
    df["mv_change_1y_pct"]
    - df["previous_mv_change_1y_pct"]
)


trajectory_features = [
    "previous_market_value",
    "previous_mv_change_1y_pct",
    "mv_change_acceleration",
]

print("\nTrajectory feature coverage:")
for col in trajectory_features:
    print(
        f"{col}: "
        f"{df[col].notna().sum()}/{len(df)}"
    )


# ============================================================
# BUILD THE SAME E2+ FEATURE SET
# ============================================================

base_features = [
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

    # Existing context features
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# Add ONLY the 3 trajectory features
features = base_features + trajectory_features

print("\nBase features:", len(base_features))
print("Trajectory features:", len(trajectory_features))
print("Total features:", len(features))


# ============================================================
# TARGET
# ============================================================

target = "log_value_change"

required = features + [
    target,
    "next_market_value_eur",
    "season_num",
    "player_name",
]


missing = [c for c in required if c not in df.columns]

if missing:
    print("\nMissing columns:")
    print(missing)
    raise ValueError("Required columns are missing.")


# ============================================================
# ROLLING VALIDATION
# ============================================================

folds = [
    {
        "name": "2021",
        "train_seasons": [2020],
        "val_season": 2021,
    },
    {
        "name": "2022",
        "train_seasons": [2020, 2021],
        "val_season": 2022,
    },
    {
        "name": "2023",
        "train_seasons": [2020, 2021, 2022],
        "val_season": 2023,
    },
]


results = []


for fold in folds:

    print("\n" + "=" * 60)
    print("FOLD:", fold["name"])
    print("=" * 60)

    train = df[
        df["season_num"].isin(fold["train_seasons"])
    ].copy()

    val = df[
        df["season_num"] == fold["val_season"]
    ].copy()

    X_train = train[features].copy()
    X_val = val[features].copy()

    y_train = train[target]
    y_val = val[target]


    # --------------------------------------------------------
    # 450-MINUTE STABILITY RULE
    # --------------------------------------------------------

    per90_features = [
        c for c in features
        if "_per_90" in c
    ]

    for col in per90_features:

        if col in X_train.columns:
            X_train.loc[
                train["minutes_played"] < 450,
                col
            ] = np.nan

        if col in X_val.columns:
            X_val.loc[
                val["minutes_played"] < 450,
                col
            ] = np.nan


    # --------------------------------------------------------
    # IMPUTE USING TRAINING DATA ONLY
    # --------------------------------------------------------

    imputer = SimpleImputer(strategy="median")

    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)


    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train_imp,
        y_train
    )


    # --------------------------------------------------------
    # PREDICT LOG RATIO
    # --------------------------------------------------------

    predicted_log_change = model.predict(
        X_val_imp
    )

    predicted_value = (
        val["current_market_value_eur"].values
        * np.exp(predicted_log_change)
    )

    actual_value = (
        val["next_market_value_eur"].values
    )


    # --------------------------------------------------------
    # MODEL MAE / RMSE
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # CURRENT VALUE BASELINE
    # --------------------------------------------------------

    baseline_prediction = (
        val["current_market_value_eur"].values
    )

    baseline_mae = mean_absolute_error(
        actual_value,
        baseline_prediction
    )


    improvement = (
        (baseline_mae - model_mae)
        / baseline_mae
        * 100
    )


    results.append({
        "fold": fold["name"],
        "train_rows": len(train),
        "validation_rows": len(val),
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "baseline_mae": baseline_mae,
        "improvement_pct": improvement,
    })


    print(f"Train rows:      {len(train)}")
    print(f"Validation rows: {len(val)}")
    print()
    print(
        f"Model MAE:       €{model_mae:,.0f}"
    )
    print(
        f"Baseline MAE:    €{baseline_mae:,.0f}"
    )
    print(
        f"Improvement:     {improvement:.2f}%"
    )


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MARKET TRAJECTORY RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))


mean_model_mae = results_df["model_mae"].mean()
mean_baseline_mae = results_df["baseline_mae"].mean()
mean_improvement = results_df["improvement_pct"].mean()

print("\nMean rolling MAE:")
print(f"Trajectory model: €{mean_model_mae:,.0f}")
print(f"Baseline:         €{mean_baseline_mae:,.0f}")
print(f"Improvement:      {mean_improvement:.2f}%")


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:")
print(OUTPUT_FILE)