import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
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
    / "residual_correction_results.csv"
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
# PRIMARY RF CONFIG
# ============================================================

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
# LOAD DATA
# ============================================================

print("=" * 75)
print("LEAKAGE-SAFE RESIDUAL CORRECTION")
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
# PRIMARY RF FIT FUNCTION
# ============================================================

def fit_rf(train_df):

    X = train_df[
        FEATURES
    ]

    y = train_df[
        "log_value_change"
    ]

    imputer = SimpleImputer(
        strategy="median"
    )

    X_imp = imputer.fit_transform(
        X
    )

    model = RandomForestRegressor(
        **RF_PARAMS
    )

    model.fit(
        X_imp,
        y
    )

    return model, imputer


# ============================================================
# LEAKAGE-SAFE OOF PREDICTIONS
# ============================================================

def make_oof_predictions(
    train_df
):

    """
    Create out-of-fold predictions.

    Every row gets a prediction from a model that
    was NOT trained on that row.

    These predictions are then used to calculate
    leakage-safe residuals.
    """

    train_df = train_df.copy()

    oof_pred = pd.Series(
        np.nan,
        index=train_df.index,
        dtype=float
    )

    n_splits = min(
        5,
        len(train_df)
    )

    if n_splits < 2:

        raise ValueError(
            "Not enough rows for OOF predictions."
        )

    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    positions = np.arange(
        len(train_df)
    )

    for fold_number, (
        train_positions,
        valid_positions
    ) in enumerate(
        kfold.split(positions),
        start=1
    ):

        fold_train = train_df.iloc[
            train_positions
        ]

        fold_valid = train_df.iloc[
            valid_positions
        ]

        print(
            f"    OOF fold "
            f"{fold_number}/{n_splits}: "
            f"train={len(fold_train):,}, "
            f"OOF={len(fold_valid):,}"
        )

        # Train only on the fold-training rows
        model, imputer = fit_rf(
            fold_train
        )

        X_valid = imputer.transform(
            fold_valid[
                FEATURES
            ]
        )

        predictions = model.predict(
            X_valid
        )

        # Put predictions back into the
        # original dataframe indices.
        oof_pred.loc[
            fold_valid.index
        ] = predictions

    return oof_pred


# ============================================================
# OUTER ROLLING VALIDATION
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
    # OUTER TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    train = df[
        df["season"] < validation_season
    ].copy()

    valid = df[
        df["season"] == validation_season
    ].copy()


    print(
        f"\nOuter train rows: "
        f"{len(train):,}"
    )

    print(
        f"Validation rows: "
        f"{len(valid):,}"
    )


    # ========================================================
    # STEP 1 — PRIMARY RF
    # ========================================================

    print(
        "\n[1/4] Training primary RF..."
    )

    primary_model, primary_imputer = fit_rf(
        train
    )


    # ========================================================
    # STEP 2 — PRIMARY RF VALIDATION PREDICTION
    # ========================================================

    print(
        "[2/4] Predicting validation set..."
    )

    X_valid = primary_imputer.transform(
        valid[
            FEATURES
        ]
    )

    valid_rf_log_pred = (
        primary_model.predict(
            X_valid
        )
    )


    # ========================================================
    # STEP 3 — OOF RESIDUALS
    # ========================================================

    print(
        "[3/4] Creating leakage-safe OOF residuals..."
    )

    train[
        "oof_rf_prediction"
    ] = make_oof_predictions(
        train
    )

    train[
        "oof_residual"
    ] = (
        train[
            "log_value_change"
        ]
        -
        train[
            "oof_rf_prediction"
        ]
    )


    residual_train = train[
        train[
            "oof_rf_prediction"
        ].notna()
    ].copy()


    print(
        f"\nOOF residual rows: "
        f"{len(residual_train):,}"
    )


    # Safety check
    if len(residual_train) == 0:

        raise ValueError(
            "No OOF residual rows were created."
        )


    # ========================================================
    # STEP 4 — RESIDUAL MODEL
    # ========================================================

    print(
        "[4/4] Training residual model..."
    )


    residual_features = (
        FEATURES
        + [
            "oof_rf_prediction"
        ]
    )


    X_residual = residual_train[
        residual_features
    ]

    y_residual = residual_train[
        "oof_residual"
    ]


    residual_imputer = SimpleImputer(
        strategy="median"
    )

    X_residual_imp = (
        residual_imputer.fit_transform(
            X_residual
        )
    )


    residual_model = RandomForestRegressor(
        n_estimators=300,
        max_features=0.5,
        min_samples_leaf=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


    residual_model.fit(
        X_residual_imp,
        y_residual
    )


    # ========================================================
    # PREDICT RESIDUAL ON OUTER VALIDATION
    # ========================================================

    residual_input = valid[
        FEATURES
    ].copy()

    residual_input[
        "oof_rf_prediction"
    ] = valid_rf_log_pred


    X_residual_valid = (
        residual_imputer.transform(
            residual_input[
                residual_features
            ]
        )
    )


    predicted_residual = (
        residual_model.predict(
            X_residual_valid
        )
    )


    # ========================================================
    # FINAL LOG PREDICTIONS
    # ========================================================

    corrected_log_pred = (
        valid_rf_log_pred
        +
        predicted_residual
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
            valid_rf_log_pred
        )
    )


    corrected_pred_value = (
        current_value
        *
        np.exp(
            corrected_log_pred
        )
    )


    # ========================================================
    # METRICS
    # ========================================================

    rf_mae = mean_absolute_error(
        actual_value,
        rf_pred_value
    )

    corrected_mae = mean_absolute_error(
        actual_value,
        corrected_pred_value
    )


    rf_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            rf_pred_value
        )
    )

    corrected_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            corrected_pred_value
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


    corrected_improvement = (
        1
        -
        corrected_mae / naive_mae
    ) * 100


    correction_delta = (
        1
        -
        corrected_mae / rf_mae
    ) * 100


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\nRESULTS")

    print(
        f"  RF MAE:                "
        f"€{rf_mae:,.0f}"
    )

    print(
        f"  Corrected MAE:         "
        f"€{corrected_mae:,.0f}"
    )

    print(
        f"  RF RMSE:               "
        f"€{rf_rmse:,.0f}"
    )

    print(
        f"  Corrected RMSE:        "
        f"€{corrected_rmse:,.0f}"
    )

    print(
        f"  Naive MAE:             "
        f"€{naive_mae:,.0f}"
    )

    print(
        f"  RF improvement:        "
        f"{rf_improvement:.2f}%"
    )

    print(
        f"  Corrected improvement: "
        f"{corrected_improvement:.2f}%"
    )

    print(
        f"  Correction vs RF:      "
        f"{correction_delta:+.2f}%"
    )


    results.append({

        "season":
            validation_season,

        "rf_mae":
            rf_mae,

        "corrected_mae":
            corrected_mae,

        "rf_rmse":
            rf_rmse,

        "corrected_rmse":
            corrected_rmse,

        "naive_mae":
            naive_mae,

        "rf_improvement_pct":
            rf_improvement,

        "corrected_improvement_pct":
            corrected_improvement,

        "correction_vs_rf_pct":
            correction_delta,

    })


# ============================================================
# FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n")
print("=" * 75)
print("FINAL RESIDUAL CORRECTION COMPARISON")
print("=" * 75)


mean_rf_mae = (
    results_df[
        "rf_mae"
    ].mean()
)

mean_corrected_mae = (
    results_df[
        "corrected_mae"
    ].mean()
)

mean_rf_rmse = (
    results_df[
        "rf_rmse"
    ].mean()
)

mean_corrected_rmse = (
    results_df[
        "corrected_rmse"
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


mean_corrected_improvement = (
    1
    -
    mean_corrected_mae
    /
    mean_naive_mae
) * 100


mean_correction_delta = (
    1
    -
    mean_corrected_mae
    /
    mean_rf_mae
) * 100


print(
    f"\nMean RF MAE: "
    f"€{mean_rf_mae:,.0f}"
)

print(
    f"Mean corrected MAE: "
    f"€{mean_corrected_mae:,.0f}"
)

print(
    f"Mean RF RMSE: "
    f"€{mean_rf_rmse:,.0f}"
)

print(
    f"Mean corrected RMSE: "
    f"€{mean_corrected_rmse:,.0f}"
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
    f"Corrected improvement: "
    f"{mean_corrected_improvement:.2f}%"
)

print(
    f"Correction vs RF: "
    f"{mean_correction_delta:+.2f}%"
)


# ============================================================
# FOLD-BY-FOLD
# ============================================================

print("\n")
print("=" * 75)
print("FOLD-BY-FOLD CORRECTION")
print("=" * 75)


for _, row in results_df.iterrows():

    print(
        f"{int(row['season'])}: "
        f"RF €{row['rf_mae']:,.0f} -> "
        f"Corrected €{row['corrected_mae']:,.0f} "
        f"({row['correction_vs_rf_pct']:+.2f}%)"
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
    f"\nSaved results to:\n"
    f"{OUT_PATH}"
)