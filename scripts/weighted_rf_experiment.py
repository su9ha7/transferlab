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
    / "weighted_rf_results.csv"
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


RF_PARAMS = {
    "n_estimators": 500,
    "max_features": 0.5,
    "min_samples_leaf": 10,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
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
# LOAD
# ============================================================

print("=" * 75)
print("YOUNG / LOW-VALUE WEIGHTED RANDOM FOREST")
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
# CHECK
# ============================================================

required = (
    FEATURES
    + [
        "season",
        "age",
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
# SAMPLE WEIGHT FUNCTIONS
# ============================================================

def age_weights(data):
    """
    Fixed age weighting.

    <20 years      -> 2.0
    20-23 years    -> 1.5
    >=24 years     -> 1.0

    Uses only age known at prediction time.
    """

    age = data["age"]

    weights = np.ones(
        len(data)
    )

    weights[
        age < 20
    ] = 2.0

    weights[
        (age >= 20)
        &
        (age < 24)
    ] = 1.5

    return weights


def market_value_weights(data):
    """
    Fixed current-market-value weighting.

    < €5M       -> 2.0
    €5M-€20M    -> 1.5
    >= €20M     -> 1.0

    Uses only current market value.
    """

    mv = data[
        "current_market_value_eur"
    ]

    weights = np.ones(
        len(data)
    )

    weights[
        mv < 5_000_000
    ] = 2.0

    weights[
        (mv >= 5_000_000)
        &
        (mv < 20_000_000)
    ] = 1.5

    return weights


def combined_weights(data):
    """
    Combine age and current-value weighting.

    We use the average of the two component
    weights rather than multiplying them, so
    weights remain bounded between 1.0 and 2.0.
    """

    age_w = age_weights(
        data
    )

    mv_w = market_value_weights(
        data
    )

    return (
        age_w
        +
        mv_w
    ) / 2.0


# ============================================================
# EXPERIMENTS
# ============================================================

EXPERIMENTS = {

    "BASE_60": None,

    "AGE_WEIGHTED": age_weights,

    "MV_WEIGHTED": market_value_weights,

    "AGE_MV_WEIGHTED": combined_weights,

}


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    train,
    valid,
    experiment_name,
    weight_function,
):

    X_train = train[
        FEATURES
    ]

    X_valid = valid[
        FEATURES
    ]

    y_train = train[
        "log_value_change"
    ]

    # --------------------------------------------------------
    # Imputation
    # --------------------------------------------------------

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = (
        imputer.fit_transform(
            X_train
        )
    )

    X_valid_imp = (
        imputer.transform(
            X_valid
        )
    )

    # --------------------------------------------------------
    # Sample weights
    # --------------------------------------------------------

    if weight_function is None:

        sample_weights = None

    else:

        sample_weights = (
            weight_function(
                train
            )
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = RandomForestRegressor(
        **RF_PARAMS
    )

    if sample_weights is None:

        model.fit(
            X_train_imp,
            y_train
        )

    else:

        model.fit(
            X_train_imp,
            y_train,
            sample_weight=sample_weights
        )

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    pred_log_change = model.predict(
        X_valid_imp
    )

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

    predicted_value = (
        current_value
        *
        np.exp(
            pred_log_change
        )
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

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

    naive_mae = mean_absolute_error(
        actual_value,
        current_value
    )

    improvement = (
        1
        -
        mae / naive_mae
    ) * 100

    return {
        "experiment":
            experiment_name,

        "mae":
            mae,

        "rmse":
            rmse,

        "naive_mae":
            naive_mae,

        "improvement_pct":
            improvement,
    }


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


    for experiment_name, weight_function in (
        EXPERIMENTS.items()
    ):

        print(
            f"\nRunning "
            f"{experiment_name}..."
        )

        result = run_experiment(
            train,
            valid,
            experiment_name,
            weight_function
        )

        result[
            "season"
        ] = validation_season

        results.append(
            result
        )

        print(
            f"  MAE: "
            f"€{result['mae']:,.0f}"
        )

        print(
            f"  RMSE: "
            f"€{result['rmse']:,.0f}"
        )

        print(
            f"  Improvement: "
            f"{result['improvement_pct']:.2f}%"
        )


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# MEAN SUMMARY
# ============================================================

summary = (
    results_df
    .groupby("experiment")
    .agg(
        mean_mae=(
            "mae",
            "mean"
        ),

        mean_rmse=(
            "rmse",
            "mean"
        ),

        mean_improvement=(
            "improvement_pct",
            "mean"
        ),
    )
    .reset_index()
)


print("\n")
print("=" * 75)
print("FINAL COMPARISON")
print("=" * 75)


print(
    summary.to_string(
        index=False,
        formatters={
            "mean_mae":
                lambda x:
                f"€{x:,.0f}",

            "mean_rmse":
                lambda x:
                f"€{x:,.0f}",

            "mean_improvement":
                lambda x:
                f"{x:.2f}%",
        }
    )
)


# ============================================================
# FOLD-BY-FOLD COMPARISON
# ============================================================

print("\n")
print("=" * 75)
print("FOLD-BY-FOLD VS BASE_60")
print("=" * 75)


base = (
    results_df[
        results_df["experiment"]
        == "BASE_60"
    ]
    .set_index("season")
)


for experiment_name in [
    "AGE_WEIGHTED",
    "MV_WEIGHTED",
    "AGE_MV_WEIGHTED",
]:

    print(
        f"\n{experiment_name}:"
    )

    experiment = (
        results_df[
            results_df["experiment"]
            == experiment_name
        ]
        .set_index("season")
    )

    for season in VALIDATION_SEASONS:

        base_mae = base.loc[
            season,
            "mae"
        ]

        weighted_mae = experiment.loc[
            season,
            "mae"
        ]

        delta = (
            1
            -
            weighted_mae
            /
            base_mae
        ) * 100

        print(
            f"  {season}: "
            f"Base €{base_mae:,.0f} -> "
            f"Weighted €{weighted_mae:,.0f} "
            f"({delta:+.2f}%)"
        )


# ============================================================
# WEIGHT DISTRIBUTION
# ============================================================

print("\n")
print("=" * 75)
print("WEIGHT DISTRIBUTION")
print("=" * 75)


for name, func in EXPERIMENTS.items():

    if func is None:
        continue

    weights = func(df)

    print(
        f"\n{name}:"
    )

    print(
        f"  Mean: "
        f"{weights.mean():.3f}"
    )

    print(
        f"  Min:  "
        f"{weights.min():.3f}"
    )

    print(
        f"  Max:  "
        f"{weights.max():.3f}"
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
