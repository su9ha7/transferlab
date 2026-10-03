import numpy as np
import pandas as pd
from pathlib import Path

from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATH
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "market_acceleration_features_2020_2024.csv"
)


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

FEATURES = BASE_FEATURES + MARKET_FEATURES

TARGET = "log_value_change"


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
print("Features:", len(FEATURES))


# ============================================================
# VALIDATION
# ============================================================

results = []


for val_season in [2021, 2022, 2023]:

    print("\n" + "=" * 70)
    print(f"VALIDATION SEASON: {val_season}")
    print("=" * 70)

    train = df[
        df["season"] < val_season
    ].copy()

    val = df[
        df["season"] == val_season
    ].copy()

    X_train = train[FEATURES].copy()
    X_val = val[FEATURES].copy()

    y_train = train[TARGET]
    y_val = val[TARGET]

    # --------------------------------------------------------
    # Imputation fitted ONLY on training fold
    # --------------------------------------------------------

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train = imputer.fit_transform(
        X_train
    )

    X_val = imputer.transform(
        X_val
    )

    # --------------------------------------------------------
    # LightGBM
    #
    # Deliberately conservative first test.
    # No tuning yet.
    # --------------------------------------------------------

    model = LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Predict log change
    # --------------------------------------------------------

    pred_log = model.predict(
        X_val
    )

    # Convert back to market value
    pred_value = (
        val["current_market_value_eur"].values
        * np.exp(pred_log)
    )

    actual_value = (
        val["next_market_value_eur"].values
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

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

    baseline_mae = mean_absolute_error(
        actual_value,
        val["current_market_value_eur"].values
    )

    improvement = (
        1 - mae / baseline_mae
    ) * 100

    results.append({
        "season": val_season,
        "mae": mae,
        "rmse": rmse,
        "baseline_mae": baseline_mae,
        "improvement": improvement
    })

    print(
        f"MAE:         €{mae:,.0f}"
    )

    print(
        f"RMSE:        €{rmse:,.0f}"
    )

    print(
        f"Improvement: {improvement:.2f}%"
    )


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("LIGHTGBM FINAL RESULT")
print("=" * 70)

mean_mae = results_df["mae"].mean()
mean_rmse = results_df["rmse"].mean()

print(
    f"Mean MAE:  €{mean_mae:,.0f}"
)

print(
    f"Mean RMSE: €{mean_rmse:,.0f}"
)

print(
    f"Mean baseline improvement: "
    f"{results_df['improvement'].mean():.2f}%"
)

print("\nRF benchmark: €6,258,344")

change_vs_rf = (
    (6_258_344 - mean_mae)
    / 6_258_344
) * 100

print(
    f"LightGBM vs RF: "
    f"{change_vs_rf:+.2f}%"
)

print("\n" + results_df.to_string(index=False))

print("\nDone.")