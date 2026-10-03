import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(
    f"{_REPO_ROOT}"
)

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)

SEED = 42


# ============================================================
# SAME 41 FEATURES AS OFFICIAL RF
# ============================================================

FEATURES = [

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

df = pd.read_csv(DATA_FILE)

print("=" * 70)
print("RF ERROR SEGMENTATION")
print("=" * 70)

print("Dataset:", df.shape)


# ============================================================
# TARGET
# ============================================================

if "log_value_change" not in df.columns:

    df["log_value_change"] = np.log(
        df["next_market_value_eur"]
        / df["current_market_value_eur"]
    )


df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=[
        "current_market_value_eur",
        "next_market_value_eur",
        "log_value_change",
    ]
).copy()


# ============================================================
# 450-MINUTE RULE
# ============================================================

PER90_FEATURES = [
    f for f in FEATURES
    if "_per_90" in f
]


def apply_low_minute_rule(data):

    data = data.copy()

    low_minutes = (
        data["minutes_played"] < 450
    )

    data.loc[
        low_minutes,
        PER90_FEATURES
    ] = np.nan

    return data


# ============================================================
# ROLLING FOLDS
# ============================================================

FOLDS = [
    (2021, [2020]),
    (2022, [2020, 2021]),
    (2023, [2020, 2021, 2022]),
]


all_predictions = []


for validation_season, train_seasons in FOLDS:

    print("\n")
    print("=" * 70)
    print(
        f"FOLD {validation_season}: "
        f"TRAIN {train_seasons}"
    )
    print("=" * 70)


    train = df[
        df["season"].isin(train_seasons)
    ].copy()

    val = df[
        df["season"] == validation_season
    ].copy()


    # --------------------------------------------------------
    # LOW-MINUTE RULE
    # --------------------------------------------------------

    train = apply_low_minute_rule(train)
    val = apply_low_minute_rule(val)


    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    X_train = train[FEATURES].copy()
    X_val = val[FEATURES].copy()

    y_train = train[
        "log_value_change"
    ].values


    # --------------------------------------------------------
    # IMPUTE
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
    # SAME RF
    # --------------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=SEED,
        n_jobs=-1,
    )


    model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    pred_log_change = model.predict(
        X_val
    )


    predicted_value = (
        val[
            "current_market_value_eur"
        ].values
        * np.exp(pred_log_change)
    )


    actual_value = val[
        "next_market_value_eur"
    ].values


    # --------------------------------------------------------
    # SAVE ROW-LEVEL PREDICTIONS
    # --------------------------------------------------------

    fold_predictions = val.copy()

    fold_predictions[
        "predicted_market_value"
    ] = predicted_value

    fold_predictions[
        "actual_market_value"
    ] = actual_value

    fold_predictions[
        "absolute_error"
    ] = np.abs(
        actual_value
        - predicted_value
    )

    fold_predictions[
        "percentage_error"
    ] = (
        np.abs(
            actual_value
            - predicted_value
        )
        / np.maximum(
            actual_value,
            1
        )
        * 100
    )

    fold_predictions[
        "validation_season"
    ] = validation_season


    all_predictions.append(
        fold_predictions
    )


# ============================================================
# COMBINE
# ============================================================

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)


print("\n")
print("=" * 70)
print("OVERALL ERROR")
print("=" * 70)

print(
    f"Rows: {len(predictions)}"
)

print(
    f"MAE: "
    f"€{predictions['absolute_error'].mean():,.0f}"
)


# ============================================================
# HELPER FUNCTION
# ============================================================

def segment_report(
    data,
    column
):

    result = (
        data
        .groupby(column, observed=True)
        .agg(
            players=(
                "absolute_error",
                "size"
            ),

            mean_mae=(
                "absolute_error",
                "mean"
            ),

            median_error=(
                "absolute_error",
                "median"
            ),

            mean_actual_value=(
                "actual_market_value",
                "mean"
            ),

            mean_predicted_value=(
                "predicted_market_value",
                "mean"
            ),
        )
        .reset_index()
    )

    return result


# ============================================================
# 1. MARKET VALUE BUCKETS
# ============================================================

predictions["value_bucket"] = pd.cut(
    predictions[
        "current_market_value_eur"
    ],
    bins=[
        0,
        1_000_000,
        5_000_000,
        10_000_000,
        25_000_000,
        50_000_000,
        np.inf,
    ],
    labels=[
        "<€1M",
        "€1–5M",
        "€5–10M",
        "€10–25M",
        "€25–50M",
        "€50M+",
    ],
)


print("\n")
print("=" * 70)
print("1. ERROR BY CURRENT MARKET VALUE")
print("=" * 70)

print(
    segment_report(
        predictions,
        "value_bucket"
    ).to_string(
        index=False,
        formatters={
            "mean_mae":
                lambda x: f"€{x:,.0f}",
            "median_error":
                lambda x: f"€{x:,.0f}",
            "mean_actual_value":
                lambda x: f"€{x:,.0f}",
            "mean_predicted_value":
                lambda x: f"€{x:,.0f}",
        },
    )
)


# ============================================================
# 2. AGE BUCKETS
# ============================================================

predictions["age_bucket"] = pd.cut(
    predictions["age"],
    bins=[
        0,
        20,
        23,
        26,
        30,
        100,
    ],
    labels=[
        "<20",
        "20–23",
        "23–26",
        "26–30",
        "30+",
    ],
)


print("\n")
print("=" * 70)
print("2. ERROR BY AGE")
print("=" * 70)

print(
    segment_report(
        predictions,
        "age_bucket"
    ).to_string(
        index=False,
        formatters={
            "mean_mae":
                lambda x: f"€{x:,.0f}",
            "median_error":
                lambda x: f"€{x:,.0f}",
            "mean_actual_value":
                lambda x: f"€{x:,.0f}",
            "mean_predicted_value":
                lambda x: f"€{x:,.0f}",
        },
    )
)


# ============================================================
# 3. POSITION
# ============================================================

print("\n")
print("=" * 70)
print("3. ERROR BY POSITION")
print("=" * 70)

print(
    segment_report(
        predictions,
        "position"
    ).to_string(
        index=False,
        formatters={
            "mean_mae":
                lambda x: f"€{x:,.0f}",
            "median_error":
                lambda x: f"€{x:,.0f}",
            "mean_actual_value":
                lambda x: f"€{x:,.0f}",
            "mean_predicted_value":
                lambda x: f"€{x:,.0f}",
        },
    )
)


# ============================================================
# 4. MINUTES
# ============================================================

predictions["minutes_bucket"] = pd.cut(
    predictions["minutes_played"],
    bins=[
        0,
        450,
        900,
        1800,
        2700,
        np.inf,
    ],
    labels=[
        "<450",
        "450–900",
        "900–1800",
        "1800–2700",
        "2700+",
    ],
)


print("\n")
print("=" * 70)
print("4. ERROR BY MINUTES PLAYED")
print("=" * 70)

print(
    segment_report(
        predictions,
        "minutes_bucket"
    ).to_string(
        index=False,
        formatters={
            "mean_mae":
                lambda x: f"€{x:,.0f}",
            "median_error":
                lambda x: f"€{x:,.0f}",
            "mean_actual_value":
                lambda x: f"€{x:,.0f}",
            "mean_predicted_value":
                lambda x: f"€{x:,.0f}",
        },
    )
)


# ============================================================
# 5. CLUB MOVEMENT
# ============================================================

if "clubs_in_season" in predictions.columns:

    predictions["club_count"] = (
        predictions[
            "clubs_in_season"
        ]
        .fillna("")
        .astype(str)
        .str.split(",")
        .apply(
            lambda x:
            len([
                c for c in x
                if c.strip()
            ])
        )
    )

    predictions["club_change"] = np.where(
        predictions["club_count"] > 1,
        "Multiple clubs",
        "Single club",
    )


    print("\n")
    print("=" * 70)
    print("5. ERROR BY CLUB MOVEMENT")
    print("=" * 70)

    print(
        segment_report(
            predictions,
            "club_change"
        ).to_string(
            index=False,
            formatters={
                "mean_mae":
                    lambda x: f"€{x:,.0f}",
                "median_error":
                    lambda x: f"€{x:,.0f}",
                "mean_actual_value":
                    lambda x: f"€{x:,.0f}",
                "mean_predicted_value":
                    lambda x: f"€{x:,.0f}",
            },
        )
    )


# ============================================================
# 6. WORST INDIVIDUAL ERRORS
# ============================================================

print("\n")
print("=" * 70)
print("6. TOP 25 LARGEST ERRORS")
print("=" * 70)

worst = predictions.sort_values(
    "absolute_error",
    ascending=False
).head(25)


columns_to_show = [
    "player_name",
    "season",
    "position",
    "current_market_value_eur",
    "actual_market_value",
    "predicted_market_value",
    "absolute_error",
]


available_columns = [
    c for c in columns_to_show
    if c in worst.columns
]


print(
    worst[
        available_columns
    ].to_string(
        index=False,
        formatters={
            "current_market_value_eur":
                lambda x: f"€{x:,.0f}",
            "actual_market_value":
                lambda x: f"€{x:,.0f}",
            "predicted_market_value":
                lambda x: f"€{x:,.0f}",
            "absolute_error":
                lambda x: f"€{x:,.0f}",
        },
    )
)


# ============================================================
# SAVE
# ============================================================

output_file = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rf_error_analysis_predictions.csv"
)

predictions.to_csv(
    output_file,
    index=False
)

print("\n")
print("=" * 70)
print("SAVED")
print("=" * 70)

print(output_file)

print("\n2024 TEST SET WAS NOT USED.")