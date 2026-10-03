import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

CONTEXT_PATH = f"{_REPO_ROOT}/data/processed/claude_style_features_context.csv"

PER90_PATH = f"{_REPO_ROOT}/data/processed/ml_ready_dataset_per90_enriched.csv"

N_ESTIMATORS = 500
MAX_FEATURES = 0.5
MIN_SAMPLES_LEAF = 10

MINUTES_THRESHOLD = 450

TARGET = "log_value_change"


# ============================================================
# CURRENT 41 FEATURES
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


# ============================================================
# LOAD DATA
# ============================================================

context = pd.read_csv(CONTEXT_PATH)
stats = pd.read_csv(PER90_PATH)

context["season"] = context["season"].astype(int)
stats["season"] = stats["season"].astype(int)

print("=" * 70)
print("E2+ EFFICIENCY FEATURES — ROLLING VALIDATION")
print("=" * 70)

print(f"Context dataset: {context.shape}")
print(f"Stats dataset:   {stats.shape}")


# ============================================================
# COLUMN FINDER
# ============================================================

def find_column(candidates, dataframe):

    for col in candidates:

        if col in dataframe.columns:
            return col

    return None


# ============================================================
# AVAILABLE SOURCE COLUMNS
# ============================================================

GOALS = find_column(
    ["pl_goals"],
    stats
)

XG = find_column(
    ["pl_expectedGoals"],
    stats
)

SHOTS = find_column(
    ["pl_totalShots"],
    stats
)

SHOTS_ON_TARGET = find_column(
    ["pl_shotsOnTargetIncGoals"],
    stats
)

SUCCESSFUL_DRIBBLES = find_column(
    ["pl_successfulDribbles"],
    stats
)

UNSUCCESSFUL_DRIBBLES = find_column(
    ["pl_unsuccessfulDribbles"],
    stats
)

TOTAL_PASSES = find_column(
    ["pl_totalPasses"],
    stats
)

GROUND_DUELS_WON = find_column(
    ["pl_groundDuelsWon"],
    stats
)

GROUND_DUELS = find_column(
    ["pl_groundDuels"],
    stats
)

AERIAL_DUELS_WON = find_column(
    ["pl_aerialDuelsWon"],
    stats
)

AERIAL_DUELS = find_column(
    ["pl_aerialDuels"],
    stats
)

MINUTES = find_column(
    ["pl_timePlayed"],
    stats
)


print("\nSource columns found:")

source_columns = {
    "goals": GOALS,
    "expected_goals": XG,
    "shots": SHOTS,
    "shots_on_target": SHOTS_ON_TARGET,
    "successful_dribbles": SUCCESSFUL_DRIBBLES,
    "unsuccessful_dribbles": UNSUCCESSFUL_DRIBBLES,
    "total_passes": TOTAL_PASSES,
    "ground_duels_won": GROUND_DUELS_WON,
    "ground_duels": GROUND_DUELS,
    "aerial_duels_won": AERIAL_DUELS_WON,
    "aerial_duels": AERIAL_DUELS,
    "minutes": MINUTES,
}

for name, col in source_columns.items():

    print(
        f"{name:25s} -> {col}"
    )


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    GOALS,
    XG,
    SHOTS,
    SHOTS_ON_TARGET,
    SUCCESSFUL_DRIBBLES,
    UNSUCCESSFUL_DRIBBLES,
    GROUND_DUELS_WON,
    GROUND_DUELS,
    AERIAL_DUELS_WON,
    AERIAL_DUELS,
    MINUTES,
]

missing = [
    name
    for name, col in source_columns.items()
    if col is None
    and name not in [
        "total_passes"
    ]
]

if missing:

    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing)
    )


# ============================================================
# MERGE
# ============================================================

stats_keep = [
    "player_name",
    "season",
    GOALS,
    XG,
    SHOTS,
    SHOTS_ON_TARGET,
    SUCCESSFUL_DRIBBLES,
    UNSUCCESSFUL_DRIBBLES,
    GROUND_DUELS_WON,
    GROUND_DUELS,
    AERIAL_DUELS_WON,
    AERIAL_DUELS,
    MINUTES,
]

# Add total passes only if available
if TOTAL_PASSES is not None:
    stats_keep.append(TOTAL_PASSES)


stats_small = stats[stats_keep].copy()

stats_small = (
    stats_small
    .drop_duplicates(
        subset=[
            "player_name",
            "season"
        ]
    )
)


df = context.merge(
    stats_small,
    on=[
        "player_name",
        "season"
    ],
    how="left",
    validate="one_to_one"
)

print(
    f"\nMerged dataset shape: {df.shape}"
)


# ============================================================
# E2+ FEATURES
# ============================================================

efficiency_features = []


# ------------------------------------------------------------
# 1. ATTACK SHOT ACCURACY
# ------------------------------------------------------------

df["att_shot_accuracy_pct"] = np.nan

attack_shot_mask = (
    (df["position"] == "Attack")
    &
    (df[SHOTS] >= 10)
)

df.loc[
    attack_shot_mask,
    "att_shot_accuracy_pct"
] = (
    df.loc[
        attack_shot_mask,
        SHOTS_ON_TARGET
    ]
    /
    df.loc[
        attack_shot_mask,
        SHOTS
    ]
)

efficiency_features.append(
    "att_shot_accuracy_pct"
)


# ------------------------------------------------------------
# 2. ATTACK FINISHING DELTA
# ------------------------------------------------------------

df["att_finishing_delta_per_90"] = np.nan

attack_finish_mask = (
    (df["position"] == "Attack")
    &
    (df["minutes_played"] >= MINUTES_THRESHOLD)
)

df.loc[
    attack_finish_mask,
    "att_finishing_delta_per_90"
] = (
    (
        df.loc[
            attack_finish_mask,
            GOALS
        ]
        -
        df.loc[
            attack_finish_mask,
            XG
        ]
    )
    /
    (
        df.loc[
            attack_finish_mask,
            MINUTES
        ]
        / 90
    )
)

efficiency_features.append(
    "att_finishing_delta_per_90"
)


# ------------------------------------------------------------
# 3. ATTACK DRIBBLE SUCCESS
# ------------------------------------------------------------

df["att_dribble_success_pct"] = np.nan

dribble_attempts = (
    df[SUCCESSFUL_DRIBBLES]
    +
    df[UNSUCCESSFUL_DRIBBLES]
)

attack_dribble_mask = (
    (df["position"] == "Attack")
    &
    (dribble_attempts >= 15)
)

df.loc[
    attack_dribble_mask,
    "att_dribble_success_pct"
] = (
    df.loc[
        attack_dribble_mask,
        SUCCESSFUL_DRIBBLES
    ]
    /
    dribble_attempts.loc[
        attack_dribble_mask
    ]
)

efficiency_features.append(
    "att_dribble_success_pct"
)


# ------------------------------------------------------------
# 4. MIDFIELD GROUND DUEL WIN %
# ------------------------------------------------------------

df["mid_ground_duel_win_pct"] = np.nan

mid_duel_mask = (
    (df["position"] == "Midfield")
    &
    (df[GROUND_DUELS] >= 30)
)

df.loc[
    mid_duel_mask,
    "mid_ground_duel_win_pct"
] = (
    df.loc[
        mid_duel_mask,
        GROUND_DUELS_WON
    ]
    /
    df.loc[
        mid_duel_mask,
        GROUND_DUELS
    ]
)

efficiency_features.append(
    "mid_ground_duel_win_pct"
)


# ------------------------------------------------------------
# 5. DEFENDER AERIAL WIN %
# ------------------------------------------------------------

df["def_aerial_win_pct"] = np.nan

def_aerial_mask = (
    (df["position"] == "Defender")
    &
    (df[AERIAL_DUELS] >= 20)
)

df.loc[
    def_aerial_mask,
    "def_aerial_win_pct"
] = (
    df.loc[
        def_aerial_mask,
        AERIAL_DUELS_WON
    ]
    /
    df.loc[
        def_aerial_mask,
        AERIAL_DUELS
    ]
)

efficiency_features.append(
    "def_aerial_win_pct"
)


# ============================================================
# CLIP PERCENTAGES
# ============================================================

percentage_features = [
    "att_shot_accuracy_pct",
    "att_dribble_success_pct",
    "mid_ground_duel_win_pct",
    "def_aerial_win_pct",
]

for col in percentage_features:

    df[col] = df[col].clip(
        lower=0,
        upper=1
    )


# ============================================================
# COVERAGE
# ============================================================

print("\nEfficiency feature coverage:")

for col in efficiency_features:

    count = df[col].notna().sum()

    print(
        f"{col:35s}"
        f"{count:4d} / {len(df)}"
    )


# ============================================================
# PER-90 FEATURES
# ============================================================

ALL_PER90_FEATURES = [
    col
    for col in BASE_FEATURES
    if "_per_90" in col
]

ALL_PER90_FEATURES.append(
    "att_finishing_delta_per_90"
)


def apply_450_rule(data):

    data = data.copy()

    low_minutes = (
        data["minutes_played"]
        < MINUTES_THRESHOLD
    )

    for col in ALL_PER90_FEATURES:

        if col in data.columns:

            data.loc[
                low_minutes,
                col
            ] = np.nan

    return data


# ============================================================
# RUN FOLD
# ============================================================

def run_fold(
    train_seasons,
    validation_season,
    use_efficiency
):

    train = df[
        df["season"].isin(train_seasons)
    ].copy()

    val = df[
        df["season"] == validation_season
    ].copy()

    train = apply_450_rule(train)
    val = apply_450_rule(val)

    if use_efficiency:

        features = (
            BASE_FEATURES
            +
            efficiency_features
        )

    else:

        features = BASE_FEATURES.copy()

    X_train = train[features].copy()
    X_val = val[features].copy()

    y_train = train[TARGET].copy()

    # --------------------------------------------------------
    # TRAIN-ONLY MEDIAN IMPUTATION
    # --------------------------------------------------------

    train_medians = X_train.median(
        numeric_only=True
    )

    X_train = X_train.fillna(
        train_medians
    )

    X_val = X_val.fillna(
        train_medians
    )

    X_train = X_train.fillna(0)
    X_val = X_val.fillna(0)

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=42,
        n_jobs=-1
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

    current_value = (
        val["current_market_value_eur"]
        .values
    )

    actual_next_value = (
        val["next_market_value_eur"]
        .values
    )

    predicted_next_value = (
        current_value
        *
        np.exp(pred_log_change)
    )

    predicted_next_value = np.maximum(
        predicted_next_value,
        0
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    model_mae = mean_absolute_error(
        actual_next_value,
        predicted_next_value
    )

    model_rmse = np.sqrt(
        mean_squared_error(
            actual_next_value,
            predicted_next_value
        )
    )

    baseline_mae = mean_absolute_error(
        actual_next_value,
        current_value
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            actual_next_value,
            current_value
        )
    )

    improvement = (
        (baseline_mae - model_mae)
        /
        baseline_mae
        *
        100
    )

    return {
        "validation_season": validation_season,
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "improvement_pct": improvement,
    }


# ============================================================
# ROLLING FOLDS
# ============================================================

folds = [
    ([2020], 2021),
    ([2020, 2021], 2022),
    ([2020, 2021, 2022], 2023),
]


results = []


# ============================================================
# CURRENT MODEL
# ============================================================

print("\n")
print("=" * 70)
print("EXPERIMENT 1: CURRENT MODEL")
print("41 features + 450-minute rule")
print("=" * 70)

for train_seasons, val_season in folds:

    result = run_fold(
        train_seasons,
        val_season,
        use_efficiency=False
    )

    result["experiment"] = "Current model"

    results.append(result)

    print(
        f"\nValidation {val_season}"
        f"\nModel MAE: €{result['model_mae']:,.0f}"
        f"\nBaseline MAE: €{result['baseline_mae']:,.0f}"
        f"\nImprovement: "
        f"{result['improvement_pct']:.2f}%"
    )


# ============================================================
# E2+ MODEL
# ============================================================

print("\n")
print("=" * 70)
print("EXPERIMENT 2: E2+ EFFICIENCY")
print(
    f"{len(BASE_FEATURES) + len(efficiency_features)} "
    "features + 450-minute rule"
)
print("=" * 70)

for train_seasons, val_season in folds:

    result = run_fold(
        train_seasons,
        val_season,
        use_efficiency=True
    )

    result["experiment"] = "E2+ efficiency"

    results.append(result)

    print(
        f"\nValidation {val_season}"
        f"\nModel MAE: €{result['model_mae']:,.0f}"
        f"\nBaseline MAE: €{result['baseline_mae']:,.0f}"
        f"\nImprovement: "
        f"{result['improvement_pct']:.2f}%"
    )


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 70)
print("ROLLING VALIDATION SUMMARY")
print("=" * 70)

print(
    results_df[
        [
            "experiment",
            "validation_season",
            "model_mae",
            "baseline_mae",
            "improvement_pct",
        ]
    ].to_string(index=False)
)


# ============================================================
# MEAN
# ============================================================

summary = (
    results_df
    .groupby("experiment")
    .agg(
        mean_model_mae=("model_mae", "mean"),
        mean_baseline_mae=("baseline_mae", "mean"),
        mean_improvement_pct=(
            "improvement_pct",
            "mean"
        ),
    )
    .reset_index()
)

print("\n")
print("=" * 70)
print("MEAN ACROSS 3 VALIDATION FOLDS")
print("=" * 70)

print(
    summary.to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_PATH = (
    f"{_REPO_ROOT}"
    "/data/processed/efficiency_feature_results.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved results to:")
print(OUTPUT_PATH)

print("\n2024-25 TEST SET WAS NOT USED.")