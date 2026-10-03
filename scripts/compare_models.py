import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

BASE = f"{_REPO_ROOT}"

PER90_PATH = (
    BASE +
    "/data/processed/ml_ready_dataset_per90_enriched.csv"
)

CONTEXT_PATH = (
    BASE +
    "/data/processed/claude_style_features_context.csv"
)

OUTPUT_PATH = (
    BASE +
    "/data/processed/model_comparison_results.csv"
)


# ============================================================
# CONFIG
# ============================================================

MINUTES_THRESHOLD = 450

N_ESTIMATORS = 500
MAX_FEATURES = 0.5
MIN_SAMPLES_LEAF = 10


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("BUILDING E2+ FEATURES AND COMPARING MODELS")
print("=" * 70)

per90 = pd.read_csv(PER90_PATH)
context = pd.read_csv(CONTEXT_PATH)

per90["season"] = per90["season"].astype(int)
context["season"] = context["season"].astype(int)

print(f"\nPer90 dataset: {per90.shape}")
print(f"Context dataset: {context.shape}")


# ============================================================
# MERGE
# ============================================================

keys = [
    "player_name",
    "season"
]

df = context.merge(
    per90,
    on=keys,
    how="left",
    suffixes=("", "_per90source")
)

print(f"Merged dataset: {df.shape}")


# ============================================================
# CREATE E2 EFFICIENCY FEATURES
# ============================================================

print("\nCreating E2 efficiency features...")


# ------------------------------------------------------------
# Attack: Shot accuracy
# ------------------------------------------------------------

df["att_shot_accuracy_pct"] = np.where(
    df["pl_totalShots"] >= 10,
    (
        df["pl_shotsOnTargetIncGoals"]
        /
        df["pl_totalShots"]
    ),
    np.nan
)


# ------------------------------------------------------------
# Attack: Finishing delta per 90
#
# Approximation:
# goals - xG
# ------------------------------------------------------------

df["att_finishing_delta_per_90"] = np.where(
    df["pl_timePlayed"] >= 450,
    (
        (
            df["pl_goals"]
            -
            df["pl_expectedGoals"]
        )
        /
        (df["pl_timePlayed"] / 90)
    ),
    np.nan
)


# ------------------------------------------------------------
# Attack: Dribble success
# ------------------------------------------------------------

dribble_attempts = (
    df["pl_successfulDribbles"]
    +
    df["pl_unsuccessfulDribbles"]
)

df["att_dribble_success_pct"] = np.where(
    dribble_attempts >= 15,
    (
        df["pl_successfulDribbles"]
        /
        dribble_attempts
    ),
    np.nan
)


# ------------------------------------------------------------
# Midfield: Ground duel win %
# ------------------------------------------------------------

df["mid_ground_duel_win_pct"] = np.where(
    df["pl_groundDuels"] >= 30,
    (
        df["pl_groundDuelsWon"]
        /
        df["pl_groundDuels"]
    ),
    np.nan
)


# ------------------------------------------------------------
# Defender: Aerial duel win %
# ------------------------------------------------------------

df["def_aerial_win_pct"] = np.where(
    df["pl_aerialDuels"] >= 20,
    (
        df["pl_aerialDuelsWon"]
        /
        df["pl_aerialDuels"]
    ),
    np.nan
)


# ============================================================
# FEATURES
# ============================================================

FEATURES = [

    # -------------------------
    # Universal
    # -------------------------

    "current_market_value_eur",
    "age",
    "average_league_position",
    "minutes_played",
    "appearances",
    "assists_per_90",
    "expected_goals_per_90",
    "expected_assists_per_90",

    # -------------------------
    # Position
    # -------------------------

    "pos_Attack",
    "pos_Midfield",
    "pos_Defender",
    "pos_Goalkeeper",

    # -------------------------
    # Attack
    # -------------------------

    "attack_shots_per_90",
    "attack_shots_on_target_per_90",
    "attack_touches_box_per_90",
    "attack_successful_dribbles_per_90",
    "attack_unsuccessful_dribbles_per_90",

    # -------------------------
    # Midfield
    # -------------------------

    "midfield_key_passes_per_90",
    "midfield_through_balls_per_90",
    "midfield_passes_per_90",
    "midfield_recoveries_per_90",
    "midfield_tackles_won_per_90",
    "midfield_ground_duels_won_per_90",
    "midfield_ground_duels_per_90",

    # -------------------------
    # Defender
    # -------------------------

    "defender_tackles_won_per_90",
    "defender_interceptions_per_90",
    "defender_clearances_per_90",
    "defender_aerial_duels_won_per_90",
    "defender_aerial_duels_per_90",
    "defender_ground_duels_won_per_90",
    "defender_ground_duels_per_90",
    "defender_passes_per_90",

    # -------------------------
    # Goalkeeper
    # -------------------------

    "goalkeeper_saves_per_90",
    "goalkeeper_goals_prevented_per_90",
    "goalkeeper_clean_sheet_pct",
    "goalkeeper_high_claims_per_90",
    "goalkeeper_punches_per_90",
    "goalkeeper_long_ball_accuracy",

    # -------------------------
    # Context
    # -------------------------

    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",

    # -------------------------
    # E2 efficiency
    # -------------------------

    "att_shot_accuracy_pct",
    "att_finishing_delta_per_90",
    "att_dribble_success_pct",
    "mid_ground_duel_win_pct",
    "def_aerial_win_pct",
]


print(f"\nTotal features: {len(FEATURES)}")


# ============================================================
# CHECK FEATURES
# ============================================================

missing = [
    col
    for col in FEATURES
    if col not in df.columns
]

if missing:

    print("\nMISSING FEATURES:")

    for col in missing:
        print(" -", col)

    raise ValueError(
        "\nSome required features are missing."
    )


# ============================================================
# TARGET
# ============================================================

if "log_value_change" not in df.columns:

    df["log_value_change"] = (
        np.log(
            df["next_market_value_eur"]
        )
        -
        np.log(
            df["current_market_value_eur"]
        )
    )


# ============================================================
# 450-MINUTE RULE
# ============================================================

PER90_FEATURES = [
    col
    for col in FEATURES
    if "_per_90" in col
]


def apply_450_rule(data):

    data = data.copy()

    low_minutes = (
        data["minutes_played"]
        < MINUTES_THRESHOLD
    )

    for col in PER90_FEATURES:

        data.loc[
            low_minutes,
            col
        ] = np.nan

    return data


# ============================================================
# MODELS
# ============================================================

def build_random_forest():

    return RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=42,
        n_jobs=-1
    )


def build_ridge():

    return Pipeline(
        [
            (
                "scaler",
                StandardScaler()
            ),
            (
                "ridge",
                Ridge(alpha=10.0)
            )
        ]
    )


# ============================================================
# LIGHTGBM
# ============================================================

try:

    from lightgbm import LGBMRegressor

    LIGHTGBM_AVAILABLE = True

    print("\nLightGBM: AVAILABLE")

except ImportError:

    LIGHTGBM_AVAILABLE = False

    print("\nLightGBM: NOT INSTALLED")
    print("We'll compare RF and Ridge for now.")
    print(
        "Install later with: pip install lightgbm"
    )


def build_lightgbm():

    if not LIGHTGBM_AVAILABLE:
        return None

    return LGBMRegressor(
        n_estimators=500,
        num_leaves=10,
        min_child_samples=30,
        learning_rate=0.03,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        random_state=42,
        verbosity=-1,
        n_jobs=-1
    )


# ============================================================
# RUN ONE MODEL
# ============================================================

def evaluate_model(
    model_name,
    train_seasons,
    validation_season
):

    train = df[
        df["season"].isin(train_seasons)
    ].copy()

    val = df[
        df["season"] == validation_season
    ].copy()

    train = apply_450_rule(train)
    val = apply_450_rule(val)

    X_train = train[FEATURES].copy()
    X_val = val[FEATURES].copy()

    y_train = train[
        "log_value_change"
    ].copy()

    # --------------------------------------------------------
    # TRAIN-ONLY MEDIAN IMPUTATION
    # --------------------------------------------------------

    medians = X_train.median()

    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)

    X_train = X_train.fillna(0)
    X_val = X_val.fillna(0)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    if model_name == "Random Forest":

        model = build_random_forest()

    elif model_name == "Ridge":

        model = build_ridge()

    elif model_name == "LightGBM":

        model = build_lightgbm()

        if model is None:
            return None

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # PREDICT LOG CHANGE
    # --------------------------------------------------------

    predicted_log_change = model.predict(
        X_val
    )

    # --------------------------------------------------------
    # CONVERT BACK TO €
    # --------------------------------------------------------

    current_value = (
        val["current_market_value_eur"]
        .values
    )

    actual_value = (
        val["next_market_value_eur"]
        .values
    )

    predicted_value = (
        current_value
        *
        np.exp(predicted_log_change)
    )

    predicted_value = np.maximum(
        predicted_value,
        0
    )

    # --------------------------------------------------------
    # METRICS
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

    baseline_mae = mean_absolute_error(
        actual_value,
        current_value
    )

    improvement = (
        (
            baseline_mae
            -
            mae
        )
        /
        baseline_mae
        *
        100
    )

    return {
        "model": model_name,
        "validation_season": validation_season,
        "mae": mae,
        "rmse": rmse,
        "baseline_mae": baseline_mae,
        "improvement_pct": improvement
    }


# ============================================================
# ROLLING VALIDATION
# ============================================================

folds = [

    # Fold 1
    ([2020], 2021),

    # Fold 2
    ([2020, 2021], 2022),

    # Fold 3
    ([2020, 2021, 2022], 2023),
]


models = [
    "Random Forest",
    "Ridge",
]

if LIGHTGBM_AVAILABLE:
    models.append("LightGBM")


results = []


# ============================================================
# RUN EXPERIMENT
# ============================================================

for model_name in models:

    print("\n")
    print("=" * 70)
    print(model_name.upper())
    print("=" * 70)

    for train_seasons, validation_season in folds:

        print(
            f"\nTraining: {train_seasons}"
            f" → Validation: {validation_season}"
        )

        result = evaluate_model(
            model_name,
            train_seasons,
            validation_season
        )

        if result is None:
            continue

        results.append(result)

        print(
            f"MAE: €{result['mae']:,.0f}"
        )

        print(
            f"Improvement vs baseline: "
            f"{result['improvement_pct']:.2f}%"
        )


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 70)
print("ROLLING VALIDATION RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SUMMARY
# ============================================================

summary = (
    results_df
    .groupby("model")
    .agg(
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_baseline_mae=(
            "baseline_mae",
            "mean"
        ),
        mean_improvement_pct=(
            "improvement_pct",
            "mean"
        )
    )
    .reset_index()
    .sort_values("mean_mae")
)


print("\n")
print("=" * 70)
print("MEAN ACROSS ALL 3 ROLLING FOLDS")
print("=" * 70)

print(
    summary.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n")
print("Saved detailed results to:")
print(OUTPUT_PATH)

print("\n2024 TEST SET REMAINS COMPLETELY LOCKED.")