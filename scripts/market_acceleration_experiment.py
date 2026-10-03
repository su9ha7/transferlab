import duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


ROOT = Path(f"{_REPO_ROOT}")

ML_PATH = ROOT / "data" / "processed" / "market_history_features_2020_2024.csv"
DB_PATH = ROOT / "data" / "raw" / "transfermarket" / "transfermarkt-datasets.duckdb"
OUT_PATH = ROOT / "data" / "processed" / "market_acceleration_features_2020_2024.csv"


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
]

ACCELERATION_FEATURES = [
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

df = pd.read_csv(ML_PATH)

con = duckdb.connect(str(DB_PATH))

valuations = con.execute("""
    SELECT
        player_id,
        CAST(date AS DATE) AS date,
        market_value_in_eur
    FROM player_valuations
    WHERE market_value_in_eur IS NOT NULL
""").df()

con.close()

valuations["date"] = pd.to_datetime(valuations["date"])

valuations = valuations.sort_values(
    ["player_id", "date"]
).reset_index(drop=True)

# IMPORTANT:
# Calculate every valuation revision BEFORE filtering by time window.
# This fixes the previous 0%-coverage bug.
valuations["revision_pct"] = (
    valuations
    .groupby("player_id")["market_value_in_eur"]
    .pct_change()
)


# ============================================================
# FEATURE BUILDER
# ============================================================

def build_features(player_id, season):

    empty = {
        f: np.nan
        for f in ACCELERATION_FEATURES
    }

    if pd.isna(player_id):
        return empty

    player_id = int(player_id)
    season = int(season)

    cutoff = pd.Timestamp(
        year=season + 1,
        month=6,
        day=30
    )

    hist = valuations[
        (valuations["player_id"] == player_id) &
        (valuations["date"] <= cutoff)
    ].copy()

    if hist.empty:
        return empty

    hist = hist.sort_values("date")

    last_value = hist["market_value_in_eur"].iloc[-1]

    date_3m = cutoff - pd.DateOffset(months=3)
    date_6m = cutoff - pd.DateOffset(months=6)
    date_12m = cutoff - pd.DateOffset(months=12)

    def value_at_or_before(target):

        x = hist[hist["date"] <= target]

        if x.empty:
            return np.nan

        return x["market_value_in_eur"].iloc[-1]

    # --------------------------------------------------------
    # Value changes
    # --------------------------------------------------------

    value_3m = value_at_or_before(date_3m)
    value_6m = value_at_or_before(date_6m)
    value_12m = value_at_or_before(date_12m)

    change_3m = (
        last_value / value_3m - 1
        if pd.notna(value_3m) and value_3m > 0
        else np.nan
    )

    recent_6m_change = (
        last_value / value_6m - 1
        if pd.notna(value_6m) and value_6m > 0
        else np.nan
    )

    previous_6m_change = (
        value_6m / value_12m - 1
        if (
            pd.notna(value_6m)
            and pd.notna(value_12m)
            and value_6m > 0
            and value_12m > 0
        )
        else np.nan
    )

    # --------------------------------------------------------
    # Revision windows
    #
    # Revision was calculated BEFORE filtering.
    # --------------------------------------------------------

    rev_3m = hist[
        hist["date"] >= date_3m
    ]["revision_pct"].dropna()

    rev_recent_6m = hist[
        hist["date"] >= date_6m
    ].copy()

    rev_previous_6m = hist[
        (hist["date"] >= date_12m) &
        (hist["date"] < date_6m)
    ].copy()

    # --------------------------------------------------------
    # Trends
    # --------------------------------------------------------

    def trend(x):

        if len(x) < 2:
            return np.nan

        days = (
            x["date"] - x["date"].min()
        ).dt.days.to_numpy(dtype=float)

        values = x["market_value_in_eur"].to_numpy(
            dtype=float
        )

        if np.ptp(days) == 0:
            return np.nan

        return np.polyfit(
            days,
            np.log1p(values),
            1
        )[0]

    recent_trend = trend(rev_recent_6m)
    previous_trend = trend(rev_previous_6m)

    acceleration = (
        recent_trend - previous_trend
        if (
            pd.notna(recent_trend)
            and pd.notna(previous_trend)
        )
        else np.nan
    )

    # --------------------------------------------------------
    # Recent revision statistics
    # --------------------------------------------------------

    if len(rev_3m) > 0:

        up = rev_3m[rev_3m > 0]
        down = rev_3m[rev_3m < 0]

        largest_up = (
            up.max()
            if len(up)
            else np.nan
        )

        largest_down = (
            down.min()
            if len(down)
            else np.nan
        )

        revision_count = len(rev_3m)

    else:

        largest_up = np.nan
        largest_down = np.nan
        revision_count = 0

    # --------------------------------------------------------
    # Most recent revision
    # --------------------------------------------------------

    all_revisions = hist["revision_pct"].dropna()

    last_revision = (
        all_revisions.iloc[-1]
        if len(all_revisions)
        else np.nan
    )

    return {
        "tm_mv_change_3m_pct": change_3m,
        "tm_recent_6m_change_pct": recent_6m_change,
        "tm_previous_6m_change_pct": previous_6m_change,
        "tm_trend_recent_6m": recent_trend,
        "tm_trend_previous_6m": previous_trend,
        "tm_trend_acceleration": acceleration,
        "tm_revisions_3m": revision_count,
        "tm_largest_up_revision_3m": largest_up,
        "tm_largest_down_revision_3m": largest_down,
        "tm_last_revision_pct": last_revision,
    }


# ============================================================
# BUILD
# ============================================================

print("\n" + "=" * 70)
print("BUILDING CORRECTED ACCELERATION FEATURES")
print("=" * 70)

records = []

for i, row in df.iterrows():

    if i % 200 == 0:
        print(f"Processing {i}/{len(df)}")

    records.append(
        build_features(
            row["tm_player_id"],
            row["season"]
        )
    )

accel_df = pd.DataFrame(records)

df = pd.concat(
    [
        df.reset_index(drop=True),
        accel_df
    ],
    axis=1
)


# ============================================================
# COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("CORRECTED FEATURE COVERAGE")
print("=" * 70)

for col in ACCELERATION_FEATURES:

    coverage = (
        df[col].notna().mean() * 100
    )

    print(
        f"{col:35s}: "
        f"{coverage:6.1f}%"
    )


df.to_csv(
    OUT_PATH,
    index=False
)


# ============================================================
# VALIDATION
# ============================================================

def validate(features):

    results = []

    for val_season in [2021, 2022, 2023]:

        train = df[
            df["season"] < val_season
        ]

        val = df[
            df["season"] == val_season
        ]

        X_train = train[features]
        X_val = val[features]

        y_train = train[TARGET]
        y_val = val[TARGET]

        imputer = SimpleImputer(
            strategy="median"
        )

        X_train = imputer.fit_transform(
            X_train
        )

        X_val = imputer.transform(
            X_val
        )

        model = RandomForestRegressor(
            n_estimators=500,
            max_features=0.5,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            X_train,
            y_train
        )

        pred_log = model.predict(X_val)

        pred_value = (
            val["current_market_value_eur"].values
            * np.exp(pred_log)
        )

        actual = (
            val["next_market_value_eur"].values
        )

        mae = mean_absolute_error(
            actual,
            pred_value
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                pred_value
            )
        )

        baseline = mean_absolute_error(
            actual,
            val["current_market_value_eur"].values
        )

        improvement = (
            1 - mae / baseline
        ) * 100

        results.append({
            "season": val_season,
            "mae": mae,
            "rmse": rmse,
            "improvement": improvement
        })

        print(
            f"{val_season}: "
            f"MAE €{mae:,.0f} | "
            f"RMSE €{rmse:,.0f} | "
            f"Improvement {improvement:.2f}%"
        )

    return pd.DataFrame(results)


# ============================================================
# MARKET HISTORY
# ============================================================

print("\n" + "=" * 70)
print("MARKET HISTORY BASE")
print("=" * 70)

market_results = validate(
    BASE_FEATURES + MARKET_FEATURES
)

market_mae = market_results["mae"].mean()


# ============================================================
# CORRECTED EXTENDED MODEL
# ============================================================

print("\n" + "=" * 70)
print("MARKET HISTORY + CORRECTED ACCELERATION")
print("=" * 70)

extended_results = validate(
    BASE_FEATURES
    + MARKET_FEATURES
    + ACCELERATION_FEATURES
)

extended_mae = extended_results["mae"].mean()

change = (
    (market_mae - extended_mae)
    / market_mae
) * 100


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

print(
    f"Market history:       "
    f"€{market_mae:,.0f}"
)

print(
    f"+ Corrected accel.:    "
    f"€{extended_mae:,.0f}"
)

print(
    f"Change:                "
    f"{change:+.2f}%"
)

print("\nDone.")