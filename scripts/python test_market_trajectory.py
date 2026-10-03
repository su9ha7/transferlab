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

OUTPUT_FILE = BASE + "/market_trajectory_ablation_results.csv"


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

df = context.copy()

df["season_num"] = pd.to_numeric(
    df["season"],
    errors="coerce"
)

df = df.sort_values(
    ["player_name", "season_num"]
).reset_index(drop=True)


# Previous season market value
df["previous_market_value"] = (
    df.groupby("player_name")["current_market_value_eur"]
    .shift(1)
)


# Current 1-year market value change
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


# Previous year's market value change
df["previous_mv_change_1y_pct"] = (
    df.groupby("player_name")["mv_change_1y_pct"]
    .shift(1)
)


# Acceleration / deceleration
df["mv_change_acceleration"] = (
    df["mv_change_1y_pct"]
    - df["previous_mv_change_1y_pct"]
)


# ============================================================
# COVERAGE
# ============================================================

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
# BASE FEATURES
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

    # Existing context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# ============================================================
# ABLATION EXPERIMENTS
# ============================================================
#
# NOTE:
# mv_change_1y_pct is ALREADY in base_features.
#
# Therefore we test the genuinely additional trajectory
# features individually and together.
#
# ============================================================

experiments = {

    "base_only": [],

    "base_plus_previous_mv": [
        "previous_market_value",
    ],

    "base_plus_previous_mv_change": [
        "previous_mv_change_1y_pct",
    ],

    "base_plus_acceleration": [
        "mv_change_acceleration",
    ],

    "base_plus_all_trajectory": [
        "previous_market_value",
        "previous_mv_change_1y_pct",
        "mv_change_acceleration",
    ],
}


print("\n" + "=" * 60)
print("ABLATION EXPERIMENTS")
print("=" * 60)

for name, extra_features in experiments.items():

    print(
        f"{name}: "
        f"{len(base_features) + len(extra_features)} features"
    )


# ============================================================
# TARGET
# ============================================================

target = "log_value_change"

required = (
    base_features
    + trajectory_features
    + [
        target,
        "next_market_value_eur",
        "season_num",
        "player_name",
    ]
)

missing = [
    c for c in required
    if c not in df.columns
]

if missing:

    print("\nMissing columns:")
    print(missing)

    raise ValueError(
        "Required columns are missing."
    )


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


all_results = []


# ============================================================
# RUN EXPERIMENTS
# ============================================================

for experiment_name, extra_features in experiments.items():

    features = base_features + extra_features

    print("\n\n")
    print("#" * 70)
    print("EXPERIMENT:", experiment_name)
    print("#" * 70)

    experiment_results = []


    for fold in folds:

        print("\n" + "=" * 60)
        print("FOLD:", fold["name"])
        print("=" * 60)

        train = df[
            df["season_num"].isin(
                fold["train_seasons"]
            )
        ].copy()

        val = df[
            df["season_num"] == fold["val_season"]
        ].copy()


        X_train = train[features].copy()
        X_val = val[features].copy()

        y_train = train[target]
        y_val = val[target]


        # ----------------------------------------------------
        # 450-MINUTE STABILITY RULE
        # ----------------------------------------------------

        per90_features = [
            c for c in features
            if "_per_90" in c
        ]

        for col in per90_features:

            X_train.loc[
                train["minutes_played"] < 450,
                col
            ] = np.nan

            X_val.loc[
                val["minutes_played"] < 450,
                col
            ] = np.nan


        # ----------------------------------------------------
        # IMPUTATION
        # ----------------------------------------------------

        imputer = SimpleImputer(
            strategy="median"
        )

        X_train_imp = imputer.fit_transform(
            X_train
        )

        X_val_imp = imputer.transform(
            X_val
        )


        # ----------------------------------------------------
        # RANDOM FOREST
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # MODEL METRICS
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # BASELINE
        # ----------------------------------------------------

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


        result = {

            "experiment": experiment_name,

            "fold": fold["name"],

            "train_rows": len(train),

            "validation_rows": len(val),

            "feature_count": len(features),

            "model_mae": model_mae,

            "model_rmse": model_rmse,

            "baseline_mae": baseline_mae,

            "improvement_pct": improvement,

        }

        experiment_results.append(result)
        all_results.append(result)


        print(
            f"Features:        {len(features)}"
        )

        print(
            f"Model MAE:       €{model_mae:,.0f}"
        )

        print(
            f"Baseline MAE:    €{baseline_mae:,.0f}"
        )

        print(
            f"Improvement:     {improvement:.2f}%"
        )


    # ========================================================
    # EXPERIMENT SUMMARY
    # ========================================================

    exp_df = pd.DataFrame(
        experiment_results
    )

    print("\nExperiment mean:")

    print(
        f"Mean MAE: "
        f"€{exp_df['model_mae'].mean():,.0f}"
    )

    print(
        f"Mean improvement: "
        f"{exp_df['improvement_pct'].mean():.2f}%"
    )


# ============================================================
# FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(
    all_results
)


summary = (
    results_df
    .groupby("experiment")
    .agg(
        mean_mae=("model_mae", "mean"),
        mean_rmse=("model_rmse", "mean"),
        mean_baseline_mae=("baseline_mae", "mean"),
        mean_improvement_pct=(
            "improvement_pct",
            "mean"
        ),
    )
    .reset_index()
)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n\n")
print("=" * 70)
print("FINAL ABLATION RESULTS")
print("=" * 70)

print(
    summary.to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved detailed results:")
print(OUTPUT_FILE)