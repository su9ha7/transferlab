import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)

from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    f"{_REPO_ROOT}"
)

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "market_acceleration_features_2020_2024.csv"
)

OUT_PATH = (
    ROOT
    / "data"
    / "processed"
    / "hist_gradient_boosting_results.csv"
)


# ============================================================
# CONFIG
# ============================================================

RANDOM_STATE = 42

VALIDATION_SEASONS = [
    2021,
    2022,
    2023,
]


# ============================================================
# RANDOM FOREST CONFIG
# ============================================================

RF_PARAMS = {
    "n_estimators": 500,
    "max_features": 0.5,
    "min_samples_leaf": 10,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# ============================================================
# HISTOGRAM GRADIENT BOOSTING CONFIG
# ============================================================

HGB_PARAMS = {
    "loss": "squared_error",
    "learning_rate": 0.03,
    "max_iter": 500,
    "max_leaf_nodes": 15,
    "max_depth": None,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "random_state": RANDOM_STATE,
}


# ============================================================
# 60 OFFICIAL FEATURES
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


FEATURES = (
    BASE_FEATURES
    + MARKET_FEATURES
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("HISTOGRAM GRADIENT BOOSTING EXPERIMENT")
print("=" * 75)

df = pd.read_csv(
    DATA_PATH
)

print(
    f"\nDataset shape: {df.shape}"
)

print(
    f"Features: {len(FEATURES)}"
)


# ============================================================
# CHECK COLUMNS
# ============================================================

required = (
    FEATURES
    + [
        "season",
        "current_market_value_eur",
        "next_market_value_eur",
    ]
)

missing = [
    col
    for col in required
    if col not in df.columns
]

if missing:

    print("\nMissing columns:")

    for col in missing:
        print(
            f"  {col}"
        )

    raise ValueError(
        f"{len(missing)} required columns are missing."
    )


# ============================================================
# TARGET
# ============================================================

df["log_value_change"] = np.log(
    df["next_market_value_eur"]
    /
    df["current_market_value_eur"]
)


# ============================================================
# TRAIN / PREDICT HELPERS
# ============================================================

def train_random_forest(
    train
):

    X_train = train[
        FEATURES
    ]

    y_train = train[
        "log_value_change"
    ]

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = (
        imputer.fit_transform(
            X_train
        )
    )

    model = RandomForestRegressor(
        **RF_PARAMS
    )

    model.fit(
        X_train_imp,
        y_train
    )

    return model, imputer


def train_hist_gradient_boosting(
    train
):

    X_train = train[
        FEATURES
    ]

    y_train = train[
        "log_value_change"
    ]

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = (
        imputer.fit_transform(
            X_train
        )
    )

    model = HistGradientBoostingRegressor(
        **HGB_PARAMS
    )

    model.fit(
        X_train_imp,
        y_train
    )

    return model, imputer


# ============================================================
# ROLLING VALIDATION
# ============================================================

results = []


for validation_season in VALIDATION_SEASONS:

    print("\n")
    print("=" * 75)

    print(
        f"VALIDATION SEASON: "
        f"{validation_season}"
    )

    print("=" * 75)


    # --------------------------------------------------------
    # Rolling split
    # --------------------------------------------------------

    train = df[
        df["season"] < validation_season
    ].copy()

    valid = df[
        df["season"] == validation_season
    ].copy()


    print(
        f"\nTrain rows: "
        f"{len(train):,}"
    )

    print(
        f"Validation rows: "
        f"{len(valid):,}"
    )


    # ========================================================
    # RANDOM FOREST
    # ========================================================

    print(
        "\nTraining Random Forest..."
    )

    rf_model, rf_imputer = (
        train_random_forest(
            train
        )
    )


    X_valid_rf = (
        rf_imputer.transform(
            valid[
                FEATURES
            ]
        )
    )


    rf_log_pred = (
        rf_model.predict(
            X_valid_rf
        )
    )


    # ========================================================
    # HISTOGRAM GRADIENT BOOSTING
    # ========================================================

    print(
        "Training HistGradientBoosting..."
    )

    hgb_model, hgb_imputer = (
        train_hist_gradient_boosting(
            train
        )
    )


    X_valid_hgb = (
        hgb_imputer.transform(
            valid[
                FEATURES
            ]
        )
    )


    hgb_log_pred = (
        hgb_model.predict(
            X_valid_hgb
        )
    )


    # ========================================================
    # CONVERT TO EURO VALUES
    # ========================================================

    current_value = (
        valid[
            "current_market_value_eur"
        ].values
    )

    actual_value = (
        valid[
            "next_market_value_eur"
        ].values
    )


    rf_pred_value = (
        current_value
        *
        np.exp(
            rf_log_pred
        )
    )


    hgb_pred_value = (
        current_value
        *
        np.exp(
            hgb_log_pred
        )
    )


    # ========================================================
    # METRICS
    # ========================================================

    rf_mae = mean_absolute_error(
        actual_value,
        rf_pred_value
    )

    hgb_mae = mean_absolute_error(
        actual_value,
        hgb_pred_value
    )


    rf_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            rf_pred_value
        )
    )

    hgb_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            hgb_pred_value
        )
    )


    naive_mae = mean_absolute_error(
        actual_value,
        current_value
    )


    rf_improvement = (
        1
        -
        rf_mae / naive_mae
    ) * 100


    hgb_improvement = (
        1
        -
        hgb_mae / naive_mae
    ) * 100


    hgb_vs_rf = (
        1
        -
        hgb_mae / rf_mae
    ) * 100


    # ========================================================
    # PRINT
    # ========================================================

    print("\nRESULTS")

    print(
        f"  RF MAE:          "
        f"€{rf_mae:,.0f}"
    )

    print(
        f"  HGB MAE:         "
        f"€{hgb_mae:,.0f}"
    )

    print(
        f"  RF RMSE:         "
        f"€{rf_rmse:,.0f}"
    )

    print(
        f"  HGB RMSE:        "
        f"€{hgb_rmse:,.0f}"
    )

    print(
        f"  Naive MAE:       "
        f"€{naive_mae:,.0f}"
    )

    print(
        f"  RF improvement:  "
        f"{rf_improvement:.2f}%"
    )

    print(
        f"  HGB improvement: "
        f"{hgb_improvement:.2f}%"
    )

    print(
        f"  HGB vs RF:       "
        f"{hgb_vs_rf:+.2f}%"
    )


    results.append({

        "season":
            validation_season,

        "rf_mae":
            rf_mae,

        "hgb_mae":
            hgb_mae,

        "rf_rmse":
            rf_rmse,

        "hgb_rmse":
            hgb_rmse,

        "naive_mae":
            naive_mae,

        "rf_improvement_pct":
            rf_improvement,

        "hgb_improvement_pct":
            hgb_improvement,

        "hgb_vs_rf_pct":
            hgb_vs_rf,

    })


# ============================================================
# FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n")
print("=" * 75)
print("FINAL COMPARISON")
print("=" * 75)


mean_rf_mae = (
    results_df[
        "rf_mae"
    ].mean()
)

mean_hgb_mae = (
    results_df[
        "hgb_mae"
    ].mean()
)

mean_rf_rmse = (
    results_df[
        "rf_rmse"
    ].mean()
)

mean_hgb_rmse = (
    results_df[
        "hgb_rmse"
    ].mean()
)

mean_naive_mae = (
    results_df[
        "naive_mae"
    ].mean()
)


mean_rf_improvement = (
    1
    -
    mean_rf_mae
    /
    mean_naive_mae
) * 100


mean_hgb_improvement = (
    1
    -
    mean_hgb_mae
    /
    mean_naive_mae
) * 100


mean_hgb_vs_rf = (
    1
    -
    mean_hgb_mae
    /
    mean_rf_mae
) * 100


print(
    f"\nMean RF MAE: "
    f"€{mean_rf_mae:,.0f}"
)

print(
    f"Mean HGB MAE: "
    f"€{mean_hgb_mae:,.0f}"
)

print(
    f"Mean RF RMSE: "
    f"€{mean_rf_rmse:,.0f}"
)

print(
    f"Mean HGB RMSE: "
    f"€{mean_hgb_rmse:,.0f}"
)

print(
    f"Mean naive MAE: "
    f"€{mean_naive_mae:,.0f}"
)

print(
    f"\nRF improvement: "
    f"{mean_rf_improvement:.2f}%"
)

print(
    f"HGB improvement: "
    f"{mean_hgb_improvement:.2f}%"
)

print(
    f"HGB vs RF: "
    f"{mean_hgb_vs_rf:+.2f}%"
)


# ============================================================
# FOLD-BY-FOLD
# ============================================================

print("\n")
print("=" * 75)
print("FOLD-BY-FOLD HGB VS RF")
print("=" * 75)


for _, row in results_df.iterrows():

    print(
        f"{int(row['season'])}: "
        f"RF €{row['rf_mae']:,.0f} -> "
        f"HGB €{row['hgb_mae']:,.0f} "
        f"({row['hgb_vs_rf_pct']:+.2f}%)"
    )


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUT_PATH,
    index=False
)


print("\n")
print("=" * 75)
print("DONE")
print("=" * 75)

print(
    f"\nResults saved to:\n"
    f"{OUT_PATH}"
)