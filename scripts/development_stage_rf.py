import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

ROOT = f"{_REPO_ROOT}"

DATA_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "market_acceleration_features_2020_2024.csv"
)

OUTPUT_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "development_stage_rf_results.csv"
)

TARGET = "log_value_change"

SEASONS = [2021, 2022, 2023]

RANDOM_STATE = 42

MIN_SEGMENT_TRAIN_ROWS = 40


# ============================================================
# OFFICIAL 41 FEATURES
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

    # Context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# ============================================================
# 19 MARKET HISTORY / ACCELERATION FEATURES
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


FEATURES = BASE_FEATURES + MARKET_FEATURES


# ============================================================
# DEVELOPMENT STAGE
# ============================================================

def assign_stage(row):

    age = row["age"]
    mv = row["current_market_value_eur"]

    if pd.isna(age) or pd.isna(mv):
        return "established"

    # Young + relatively low-valued players
    if age < 23 and mv < 20_000_000:
        return "prospect"

    # Developing players
    if age < 26 and mv < 50_000_000:
        return "developing"

    # Prime players
    if age < 30 and mv < 100_000_000:
        return "prime"

    # Older / highly established players
    return "established"


# ============================================================
# RANDOM FOREST
# ============================================================

def make_rf():

    return RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("DEVELOPMENT-STAGE SEGMENTED RANDOM FOREST")
print("=" * 75)

print("\nLoading:")
print(DATA_PATH)

df = pd.read_csv(DATA_PATH)

print(f"\nDataset shape: {df.shape}")
print(f"Number of features: {len(FEATURES)}")

# ------------------------------------------------------------
# Validate columns
# ------------------------------------------------------------

missing_features = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    raise ValueError(
        "\nMissing required features:\n"
        + "\n".join(missing_features)
    )

if TARGET not in df.columns:

    raise ValueError(
        f"Missing target column: {TARGET}"
    )

required_value_columns = [
    "current_market_value_eur",
    "next_market_value_eur",
    "age",
    "season"
]

for col in required_value_columns:

    if col not in df.columns:

        raise ValueError(
            f"Missing required column: {col}"
        )


# ============================================================
# ASSIGN DEVELOPMENT STAGES
# ============================================================

df = df.copy()

df["development_stage"] = df.apply(
    assign_stage,
    axis=1
)

print("\nOverall development-stage distribution:")

print(
    df["development_stage"]
    .value_counts()
    .sort_index()
)


print("\nDevelopment-stage distribution by season:")

print(
    df.groupby(
        ["season", "development_stage"]
    )
    .size()
    .unstack(fill_value=0)
)


# ============================================================
# STORAGE
# ============================================================

results = []

all_rf_mae = []
all_segmented_mae = []

all_rf_rmse = []
all_segmented_rmse = []

all_naive_mae = []


# ============================================================
# ROLLING VALIDATION
# ============================================================

for validation_season in SEASONS:

    print("\n")
    print("=" * 75)
    print(f"VALIDATION SEASON: {validation_season}")
    print("=" * 75)

    # --------------------------------------------------------
    # Chronological split
    # --------------------------------------------------------

    train = df[
        df["season"] < validation_season
    ].copy()

    valid = df[
        df["season"] == validation_season
    ].copy()

    print(f"\nTrain rows: {len(train)}")
    print(f"Validation rows: {len(valid)}")

    # --------------------------------------------------------
    # Feature matrices
    # --------------------------------------------------------

    X_train = train[FEATURES].copy()
    X_valid = valid[FEATURES].copy()

    y_train = train[TARGET].copy()
    y_valid = valid[TARGET].copy()

    # ========================================================
    # IMPUTATION
    # ========================================================

    # IMPORTANT:
    # keep_empty_features=True prevents sklearn from dropping
    # columns that are completely missing in an early fold.
    #
    # This keeps all 60 features in every experiment.

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train_imp = imputer.fit_transform(
        X_train
    )

    X_valid_imp = imputer.transform(
        X_valid
    )

    X_train_imp = pd.DataFrame(
        X_train_imp,
        columns=FEATURES,
        index=train.index
    )

    X_valid_imp = pd.DataFrame(
        X_valid_imp,
        columns=FEATURES,
        index=valid.index
    )

    # Sanity check
    assert X_train_imp.shape[1] == 60
    assert X_valid_imp.shape[1] == 60

    print(
        f"\nFeature matrix after imputation: "
        f"{X_train_imp.shape[1]} features"
    )

    # ========================================================
    # GLOBAL RANDOM FOREST
    # ========================================================

    print("\nTraining global Random Forest...")

    global_rf = make_rf()

    global_rf.fit(
        X_train_imp,
        y_train
    )

    global_pred_log = global_rf.predict(
        X_valid_imp
    )

    # ========================================================
    # SEGMENTED RANDOM FORESTS
    # ========================================================

    print(
        "\nTraining development-stage "
        "Random Forests..."
    )

    segmented_predictions = np.zeros(
        len(valid)
    )

    stages = [
        "prospect",
        "developing",
        "prime",
        "established"
    ]

    for stage in stages:

        train_mask = (
            train["development_stage"]
            == stage
        )

        valid_mask = (
            valid["development_stage"]
            == stage
        )

        train_count = int(
            train_mask.sum()
        )

        valid_count = int(
            valid_mask.sum()
        )

        print(
            f"\n  {stage.upper()}: "
            f"train={train_count}, "
            f"validation={valid_count}"
        )

        # ----------------------------------------------------
        # No validation examples
        # ----------------------------------------------------

        if valid_count == 0:

            print(
                "    No validation rows. "
                "Skipping."
            )

            continue

        # ----------------------------------------------------
        # Not enough training data
        # ----------------------------------------------------

        if train_count < MIN_SEGMENT_TRAIN_ROWS:

            print(
                f"    Only {train_count} "
                f"training rows."
            )

            print(
                "    Using GLOBAL RF fallback."
            )

            valid_indices = np.where(
                valid_mask
            )[0]

            segmented_predictions[
                valid_indices
            ] = global_pred_log[
                valid_indices
            ]

            continue

        # ----------------------------------------------------
        # Train stage-specific RF
        # ----------------------------------------------------

        stage_rf = make_rf()

        stage_X_train = (
            X_train_imp.loc[train_mask]
        )

        stage_y_train = (
            y_train.loc[train_mask]
        )

        stage_X_valid = (
            X_valid_imp.loc[valid_mask]
        )

        print(
            f"    Training on "
            f"{len(stage_X_train)} rows..."
        )

        stage_rf.fit(
            stage_X_train,
            stage_y_train
        )

        stage_pred_log = (
            stage_rf.predict(
                stage_X_valid
            )
        )

        valid_indices = np.where(
            valid_mask
        )[0]

        segmented_predictions[
            valid_indices
        ] = stage_pred_log

        print(
            "    Segment model trained."
        )

    # ========================================================
    # LOG CHANGE → MARKET VALUE
    # ========================================================

    current_mv = valid[
        "current_market_value_eur"
    ].values

    actual_next_mv = valid[
        "next_market_value_eur"
    ].values

    # Global RF
    rf_pred_next_mv = (
        current_mv
        * np.exp(global_pred_log)
    )

    # Segmented RF
    segmented_pred_next_mv = (
        current_mv
        * np.exp(segmented_predictions)
    )

    # Naive baseline
    naive_pred_next_mv = (
        current_mv.copy()
    )

    # ========================================================
    # METRICS
    # ========================================================

    rf_mae = mean_absolute_error(
        actual_next_mv,
        rf_pred_next_mv
    )

    segmented_mae = mean_absolute_error(
        actual_next_mv,
        segmented_pred_next_mv
    )

    naive_mae = mean_absolute_error(
        actual_next_mv,
        naive_pred_next_mv
    )

    rf_rmse = np.sqrt(
        mean_squared_error(
            actual_next_mv,
            rf_pred_next_mv
        )
    )

    segmented_rmse = np.sqrt(
        mean_squared_error(
            actual_next_mv,
            segmented_pred_next_mv
        )
    )

    rf_improvement = (
        (naive_mae - rf_mae)
        / naive_mae
        * 100
    )

    segmented_improvement = (
        (naive_mae - segmented_mae)
        / naive_mae
        * 100
    )

    segmented_vs_rf = (
        (rf_mae - segmented_mae)
        / rf_mae
        * 100
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print("\nRESULTS")

    print(
        f"  RF MAE:              "
        f"€{rf_mae:,.0f}"
    )

    print(
        f"  Segmented RF MAE:    "
        f"€{segmented_mae:,.0f}"
    )

    print(
        f"  RF RMSE:             "
        f"€{rf_rmse:,.0f}"
    )

    print(
        f"  Segmented RF RMSE:   "
        f"€{segmented_rmse:,.0f}"
    )

    print(
        f"  Naive MAE:           "
        f"€{naive_mae:,.0f}"
    )

    print(
        f"  RF improvement:      "
        f"{rf_improvement:.2f}%"
    )

    print(
        f"  Segmented improvement:"
        f" {segmented_improvement:.2f}%"
    )

    print(
        f"  Segmented vs RF:     "
        f"{segmented_vs_rf:+.2f}%"
    )

    # ========================================================
    # STAGE-LEVEL RESULTS
    # ========================================================

    print("\nStage-level MAE:")

    for stage in stages:

        mask = (
            valid["development_stage"]
            .values
            == stage
        )

        if mask.sum() == 0:
            continue

        stage_rf_mae = mean_absolute_error(
            actual_next_mv[mask],
            rf_pred_next_mv[mask]
        )

        stage_segmented_mae = (
            mean_absolute_error(
                actual_next_mv[mask],
                segmented_pred_next_mv[mask]
            )
        )

        print(
            f"  {stage:12s} "
            f"n={mask.sum():3d} | "
            f"RF €{stage_rf_mae:,.0f} | "
            f"Segmented €{stage_segmented_mae:,.0f}"
        )

    # ========================================================
    # STORE RESULTS
    # ========================================================

    results.append({

        "validation_season":
            validation_season,

        "train_rows":
            len(train),

        "validation_rows":
            len(valid),

        "rf_mae":
            rf_mae,

        "segmented_rf_mae":
            segmented_mae,

        "rf_rmse":
            rf_rmse,

        "segmented_rf_rmse":
            segmented_rmse,

        "naive_mae":
            naive_mae,

        "rf_improvement_pct":
            rf_improvement,

        "segmented_improvement_pct":
            segmented_improvement,

        "segmented_vs_rf_pct":
            segmented_vs_rf
    })

    all_rf_mae.append(
        rf_mae
    )

    all_segmented_mae.append(
        segmented_mae
    )

    all_rf_rmse.append(
        rf_rmse
    )

    all_segmented_rmse.append(
        segmented_rmse
    )

    all_naive_mae.append(
        naive_mae
    )


# ============================================================
# FINAL COMPARISON
# ============================================================

mean_rf_mae = np.mean(
    all_rf_mae
)

mean_segmented_mae = np.mean(
    all_segmented_mae
)

mean_rf_rmse = np.mean(
    all_rf_rmse
)

mean_segmented_rmse = np.mean(
    all_segmented_rmse
)

mean_naive_mae = np.mean(
    all_naive_mae
)

rf_improvement = (
    (mean_naive_mae - mean_rf_mae)
    / mean_naive_mae
    * 100
)

segmented_improvement = (
    (mean_naive_mae - mean_segmented_mae)
    / mean_naive_mae
    * 100
)

segmented_vs_rf = (
    (mean_rf_mae - mean_segmented_mae)
    / mean_rf_mae
    * 100
)


# ============================================================
# FINAL PRINT
# ============================================================

print("\n")
print("=" * 75)
print("FINAL COMPARISON")
print("=" * 75)

print(
    f"\nMean RF MAE:              "
    f"€{mean_rf_mae:,.0f}"
)

print(
    f"Mean Segmented RF MAE:    "
    f"€{mean_segmented_mae:,.0f}"
)

print(
    f"Mean RF RMSE:             "
    f"€{mean_rf_rmse:,.0f}"
)

print(
    f"Mean Segmented RF RMSE:   "
    f"€{mean_segmented_rmse:,.0f}"
)

print(
    f"Mean Naive MAE:           "
    f"€{mean_naive_mae:,.0f}"
)

print(
    f"\nRF improvement:           "
    f"{rf_improvement:.2f}%"
)

print(
    f"Segmented improvement:    "
    f"{segmented_improvement:.2f}%"
)

print(
    f"Segmented vs RF:         "
    f"{segmented_vs_rf:+.2f}%"
)


# ============================================================
# FOLD-BY-FOLD COMPARISON
# ============================================================

print("\n")
print("=" * 75)
print("FOLD-BY-FOLD SEGMENTED RF VS RF")
print("=" * 75)

for result in results:

    print(
        f"{int(result['validation_season'])}: "
        f"RF €{result['rf_mae']:,.0f} -> "
        f"Segmented €"
        f"{result['segmented_rf_mae']:,.0f} "
        f"({result['segmented_vs_rf_pct']:+.2f}%)"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# DONE
# ============================================================

print("\n")
print("=" * 75)
print("DONE")
print("=" * 75)

print(
    f"\nResults saved to:\n"
    f"{OUTPUT_PATH}"
)