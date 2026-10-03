import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


ROOT = Path(f"{_REPO_ROOT}")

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
    / "best_model_rolling_predictions.csv"
)


# ============================================================
# FEATURES — BEST MODEL
# ============================================================

FEATURES = [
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

    # Market history
    "tm_mv_change_6m_pct",
    "tm_mv_change_12m_pct",
    "tm_mv_trend_12m",
    "tm_mv_volatility_12m",
    "tm_up_revisions_12m",
    "tm_down_revisions_12m",
    "tm_largest_up_revision_pct",
    "tm_largest_down_revision_pct",
    "tm_days_since_update",

    # Market acceleration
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

TARGET = "log_value_change"


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

predictions = []


# ============================================================
# ROLLING PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING LOCKED ROLLING PREDICTIONS")
print("=" * 70)

for val_season in [2021, 2022, 2023]:

    train = df[df["season"] < val_season].copy()
    val = df[df["season"] == val_season].copy()

    X_train = train[FEATURES]
    X_val = val[FEATURES]

    y_train = train[TARGET]

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)

    model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    pred_log = model.predict(X_val)

    pred_value = (
        val["current_market_value_eur"].values
        * np.exp(pred_log)
    )

    actual_value = val["next_market_value_eur"].values

    out = val[
        [
            "player_name",
            "season",
            "age",
            "current_market_value_eur",
            "next_market_value_eur",
            "tm_mv_change_3m_pct",
            "tm_mv_change_6m_pct",
            "tm_mv_change_12m_pct",
            "tm_trend_acceleration",
            "tm_last_revision_pct"
        ]
    ].copy()

    out["predicted_value"] = pred_value

    out["error"] = (
        out["next_market_value_eur"]
        - out["predicted_value"]
    )

    out["abs_error"] = out["error"].abs()

    out["actual_multiple"] = (
        out["next_market_value_eur"]
        / out["current_market_value_eur"]
    )

    out["prediction_multiple"] = (
        out["predicted_value"]
        / out["current_market_value_eur"]
    )

    predictions.append(out)

    print(
        f"{val_season}: "
        f"MAE €{out['abs_error'].mean():,.0f}"
    )


pred = pd.concat(
    predictions,
    ignore_index=True
)

pred.to_csv(
    OUT_PATH,
    index=False
)


# ============================================================
# OVERALL
# ============================================================

print("\n" + "=" * 70)
print("OVERALL ERROR")
print("=" * 70)

print(
    f"Rows: {len(pred)}"
)

print(
    f"MAE:  €{pred['abs_error'].mean():,.0f}"
)


# ============================================================
# BIGGEST ERRORS
# ============================================================

print("\n" + "=" * 70)
print("TOP 20 LARGEST ERRORS")
print("=" * 70)

top = pred.sort_values(
    "abs_error",
    ascending=False
).head(20)

print(
    top[
        [
            "player_name",
            "season",
            "age",
            "current_market_value_eur",
            "next_market_value_eur",
            "predicted_value",
            "actual_multiple",
            "error"
        ]
    ].to_string(index=False)
)


# ============================================================
# AGE BUCKETS
# ============================================================

print("\n" + "=" * 70)
print("ERROR BY AGE")
print("=" * 70)

pred["age_bucket"] = pd.cut(
    pred["age"],
    bins=[0, 20, 23, 26, 30, 100],
    labels=[
        "<20",
        "20-23",
        "23-26",
        "26-30",
        "30+"
    ]
)

age_stats = (
    pred
    .groupby("age_bucket", observed=True)
    .agg(
        players=("player_name", "size"),
        mae=("abs_error", "mean"),
        actual_multiple=("actual_multiple", "mean"),
        prediction_multiple=("prediction_multiple", "mean")
    )
)

print(age_stats.to_string())


# ============================================================
# CURRENT VALUE BUCKETS
# ============================================================

print("\n" + "=" * 70)
print("ERROR BY CURRENT MARKET VALUE")
print("=" * 70)

pred["mv_bucket"] = pd.cut(
    pred["current_market_value_eur"],
    bins=[
        0,
        1_000_000,
        5_000_000,
        10_000_000,
        25_000_000,
        50_000_000,
        np.inf
    ],
    labels=[
        "<€1M",
        "€1-5M",
        "€5-10M",
        "€10-25M",
        "€25-50M",
        "€50M+"
    ]
)

mv_stats = (
    pred
    .groupby("mv_bucket", observed=True)
    .agg(
        players=("player_name", "size"),
        mae=("abs_error", "mean"),
        actual_multiple=("actual_multiple", "mean"),
        prediction_multiple=("prediction_multiple", "mean")
    )
)

print(mv_stats.to_string())


# ============================================================
# MARKET TRAJECTORY
# ============================================================

print("\n" + "=" * 70)
print("ERROR BY 12-MONTH MARKET CHANGE")
print("=" * 70)

pred["market_trajectory_bucket"] = pd.cut(
    pred["tm_mv_change_12m_pct"],
    bins=[
        -np.inf,
        -0.20,
        0,
        0.20,
        0.50,
        1.00,
        np.inf
    ],
    labels=[
        "<-20%",
        "-20 to 0%",
        "0-20%",
        "20-50%",
        "50-100%",
        "100%+"
    ]
)

trajectory_stats = (
    pred
    .groupby(
        "market_trajectory_bucket",
        observed=True
    )
    .agg(
        players=("player_name", "size"),
        mae=("abs_error", "mean"),
        actual_multiple=("actual_multiple", "mean"),
        prediction_multiple=("prediction_multiple", "mean")
    )
)

print(
    trajectory_stats.to_string()
)


# ============================================================
# UNDER / OVER PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("SYSTEMATIC UNDER / OVER PREDICTION")
print("=" * 70)

pred["direction"] = np.where(
    pred["error"] > 0,
    "UNDERPREDICTED",
    "OVERPREDICTED"
)

print(
    pred["direction"]
    .value_counts()
    .to_string()
)


# ============================================================
# BIGGEST UNDERPREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("TOP 15 UNDERPREDICTIONS")
print("=" * 70)

print(
    pred
    .sort_values("error", ascending=False)
    .head(15)[
        [
            "player_name",
            "season",
            "age",
            "current_market_value_eur",
            "next_market_value_eur",
            "predicted_value",
            "actual_multiple",
            "tm_mv_change_12m_pct",
            "tm_mv_change_3m_pct",
            "error"
        ]
    ]
    .to_string(index=False)
)


# ============================================================
# BIGGEST OVERPREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("TOP 15 OVERPREDICTIONS")
print("=" * 70)

print(
    pred
    .sort_values("error", ascending=True)
    .head(15)[
        [
            "player_name",
            "season",
            "age",
            "current_market_value_eur",
            "next_market_value_eur",
            "predicted_value",
            "actual_multiple",
            "tm_mv_change_12m_pct",
            "tm_mv_change_3m_pct",
            "error"
        ]
    ]
    .to_string(index=False)
)


print("\n" + "=" * 70)
print("SAVED")
print("=" * 70)

print(OUT_PATH)