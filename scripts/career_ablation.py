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

ROOT = Path(f"{_REPO_ROOT}")

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "career_context_features_2020_2024.csv"
)


# ============================================================
# CONFIG
# ============================================================

RANDOM_STATE = 42

VALIDATION_SEASONS = [2021, 2022, 2023]

MODEL_PARAMS = {
    "n_estimators": 500,
    "max_features": 0.5,
    "min_samples_leaf": 10,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("CAREER CONTEXT ABLATION")
print("=" * 75)

df = pd.read_csv(DATA_PATH)

print(f"\nDataset shape: {df.shape}")


# ============================================================
# ORIGINAL 41 FEATURES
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

    # Existing context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# ============================================================
# MARKET HISTORY / ACCELERATION FEATURES
# ============================================================

MARKET_FEATURES = [

    "tm_mv_change_6m_pct",
    "tm_mv_change_12m_pct",
    "tm_mv_trend_12m",
    "tm_mv_volatility_12m",
    "tm_up_revisions_12m",
    "tm_down_revisions_12m",
    "tm_largest_up_revision_pct",
    "tm_largest_down_revision_pct",
    "tm_days_since_update",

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


# ============================================================
# CAREER FEATURES
# ============================================================

CAREER_FEATURES = [

    "tm_career_apps_to_date",
    "tm_apps_last_365d",
    "tm_career_years",
    "tm_age_at_senior_debut",
    "tm_recent_app_share",

]


# ============================================================
# CHECK COLUMNS
# ============================================================

all_required = (
    BASE_FEATURES
    + MARKET_FEATURES
    + CAREER_FEATURES
    + [
        "season",
        "current_market_value_eur",
        "next_market_value_eur",
    ]
)

missing = [
    col
    for col in all_required
    if col not in df.columns
]

if missing:

    print("\nMISSING COLUMNS:")
    for col in missing:
        print("  ", col)

    raise ValueError(
        f"\n{len(missing)} required columns are missing."
    )


print("\nFeature counts:")
print(f"  Base features:    {len(BASE_FEATURES)}")
print(f"  Market features:  {len(MARKET_FEATURES)}")
print(f"  Career features:  {len(CAREER_FEATURES)}")
print(f"  Base + market:    {len(BASE_FEATURES + MARKET_FEATURES)}")
print(f"  Full model:       {len(BASE_FEATURES + MARKET_FEATURES + CAREER_FEATURES)}")


# ============================================================
# TARGET
# ============================================================

df["log_value_change"] = np.log(
    df["next_market_value_eur"]
    /
    df["current_market_value_eur"]
)


# ============================================================
# TWO EXPERIMENTS
# ============================================================

EXPERIMENTS = {

    "BASE_60": BASE_FEATURES + MARKET_FEATURES,

    "CAREER_65": (
        BASE_FEATURES
        + MARKET_FEATURES
        + CAREER_FEATURES
    ),

}


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def run_experiment(
    data,
    feature_list,
    experiment_name
):

    print("\n")
    print("=" * 75)
    print(experiment_name)
    print("=" * 75)

    print(
        f"Features: {len(feature_list)}"
    )

    fold_results = []

    for val_season in VALIDATION_SEASONS:

        train = data[
            data["season"] < val_season
        ].copy()

        valid = data[
            data["season"] == val_season
        ].copy()


        X_train = train[feature_list]
        X_valid = valid[feature_list]

        y_train = train["log_value_change"]
        y_valid = valid["log_value_change"]


        # ----------------------------------------------------
        # Imputation fitted ONLY on training fold
        # ----------------------------------------------------

        imputer = SimpleImputer(
            strategy="median"
        )

        X_train_imp = imputer.fit_transform(
            X_train
        )

        X_valid_imp = imputer.transform(
            X_valid
        )


        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model = RandomForestRegressor(
            **MODEL_PARAMS
        )

        model.fit(
            X_train_imp,
            y_train
        )


        # ----------------------------------------------------
        # Predict log change
        # ----------------------------------------------------

        pred_log_change = model.predict(
            X_valid_imp
        )


        # ----------------------------------------------------
        # Convert back to euros
        # ----------------------------------------------------

        pred_value = (
            valid["current_market_value_eur"].values
            *
            np.exp(pred_log_change)
        )

        actual_value = (
            valid["next_market_value_eur"].values
        )


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        mae = mean_absolute_error(
            actual_value,
            pred_value
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_value,
                pred_value
            )
        )


        # Naive current-value baseline
        naive_mae = mean_absolute_error(
            actual_value,
            valid["current_market_value_eur"].values
        )


        improvement = (
            1
            -
            mae / naive_mae
        ) * 100


        fold_results.append({

            "experiment": experiment_name,
            "season": val_season,
            "mae": mae,
            "rmse": rmse,
            "naive_mae": naive_mae,
            "improvement_pct": improvement,

        })


        print(
            f"\n{val_season}:"
        )

        print(
            f"  Train rows: "
            f"{len(train):,}"
        )

        print(
            f"  Valid rows: "
            f"{len(valid):,}"
        )

        print(
            f"  MAE: "
            f"€{mae:,.0f}"
        )

        print(
            f"  RMSE: "
            f"€{rmse:,.0f}"
        )

        print(
            f"  Naive MAE: "
            f"€{naive_mae:,.0f}"
        )

        print(
            f"  Improvement: "
            f"{improvement:.2f}%"
        )


    # --------------------------------------------------------
    # Mean
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        fold_results
    )

    mean_mae = results_df["mae"].mean()
    mean_rmse = results_df["rmse"].mean()
    mean_naive = results_df["naive_mae"].mean()

    mean_improvement = (
        1
        -
        mean_mae / mean_naive
    ) * 100


    print("\n" + "-" * 75)

    print(
        f"MEAN MAE: "
        f"€{mean_mae:,.0f}"
    )

    print(
        f"MEAN RMSE: "
        f"€{mean_rmse:,.0f}"
    )

    print(
        f"MEAN NAIVE MAE: "
        f"€{mean_naive:,.0f}"
    )

    print(
        f"MEAN IMPROVEMENT: "
        f"{mean_improvement:.2f}%"
    )

    return results_df


# ============================================================
# RUN BOTH
# ============================================================

all_results = []

for experiment_name, features in EXPERIMENTS.items():

    result = run_experiment(
        df,
        features,
        experiment_name
    )

    all_results.append(result)


results = pd.concat(
    all_results,
    ignore_index=True
)


# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n")
print("=" * 75)
print("FINAL COMPARISON")
print("=" * 75)

summary = (
    results
    .groupby("experiment")
    .agg(
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_improvement=("improvement_pct", "mean"),
    )
    .reset_index()
)

print(
    summary.to_string(
        index=False,
        formatters={
            "mean_mae":
                lambda x: f"€{x:,.0f}",

            "mean_rmse":
                lambda x: f"€{x:,.0f}",

            "mean_improvement":
                lambda x: f"{x:.2f}%",
        }
    )
)


# ============================================================
# FOLD-BY-FOLD DELTA
# ============================================================

print("\n")
print("=" * 75)
print("CAREER FEATURE DELTA BY FOLD")
print("=" * 75)

base = (
    results[
        results["experiment"] == "BASE_60"
    ]
    .set_index("season")
)

career = (
    results[
        results["experiment"] == "CAREER_65"
    ]
    .set_index("season")
)


for season in VALIDATION_SEASONS:

    base_mae = base.loc[
        season,
        "mae"
    ]

    career_mae = career.loc[
        season,
        "mae"
    ]

    delta = (
        1
        -
        career_mae / base_mae
    ) * 100

    print(
        f"{season}: "
        f"Base €{base_mae:,.0f} -> "
        f"Career €{career_mae:,.0f} "
        f"({delta:+.2f}%)"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

OUT_PATH = (
    ROOT
    / "data"
    / "processed"
    / "career_ablation_results.csv"
)

results.to_csv(
    OUT_PATH,
    index=False
)

print("\n")
print("=" * 75)
print("DONE")
print("=" * 75)

print(
    f"\nResults saved to:\n{OUT_PATH}"
)