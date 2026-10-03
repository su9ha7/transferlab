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
# E2+ FEATURES
# ============================================================

E2_FEATURES = [
    "att_shot_accuracy_pct",
    "att_finishing_delta_per_90",
    "att_dribble_success_pct",
    "mid_ground_duel_win_pct",
    "def_aerial_win_pct",
]


# ============================================================
# LOAD
# ============================================================

context = pd.read_csv(CONTEXT_PATH)
stats = pd.read_csv(PER90_PATH)

context["season"] = context["season"].astype(int)
stats["season"] = stats["season"].astype(int)

print("=" * 70)
print("E3 COMPOSITE INDICES — ROLLING VALIDATION")
print("=" * 70)

print(f"Context dataset: {context.shape}")
print(f"Stats dataset:   {stats.shape}")


# ============================================================
# HELPER
# ============================================================

def find_column(candidates, dataframe):

    for col in candidates:
        if col in dataframe.columns:
            return col

    return None


# ============================================================
# SOURCE COLUMNS
# ============================================================

GOALS = find_column(["pl_goals"], stats)
XG = find_column(["pl_expectedGoals"], stats)
SHOTS = find_column(["pl_totalShots"], stats)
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


print("\nSource columns:")

for name, col in {
    "goals": GOALS,
    "xG": XG,
    "shots": SHOTS,
    "shots_on_target": SHOTS_ON_TARGET,
    "successful_dribbles": SUCCESSFUL_DRIBBLES,
    "unsuccessful_dribbles": UNSUCCESSFUL_DRIBBLES,
    "ground_duels_won": GROUND_DUELS_WON,
    "ground_duels": GROUND_DUELS,
    "aerial_duels_won": AERIAL_DUELS_WON,
    "aerial_duels": AERIAL_DUELS,
    "minutes": MINUTES,
}.items():

    print(f"{name:25s} -> {col}")


# ============================================================
# MERGE RAW STATS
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

stats_small = stats[stats_keep].copy()

stats_small = (
    stats_small
    .drop_duplicates(
        subset=["player_name", "season"]
    )
)

df = context.merge(
    stats_small,
    on=["player_name", "season"],
    how="left",
    validate="one_to_one"
)

print(f"\nMerged dataset: {df.shape}")


# ============================================================
# CREATE E2 FEATURES
# ============================================================

# ------------------------------------------------------------
# ATTACK SHOT ACCURACY
# ------------------------------------------------------------

df["att_shot_accuracy_pct"] = np.nan

mask = (
    (df["position"] == "Attack")
    &
    (df[SHOTS] >= 10)
)

df.loc[mask, "att_shot_accuracy_pct"] = (
    df.loc[mask, SHOTS_ON_TARGET]
    /
    df.loc[mask, SHOTS]
)


# ------------------------------------------------------------
# ATTACK FINISHING DELTA
# ------------------------------------------------------------

df["att_finishing_delta_per_90"] = np.nan

mask = (
    (df["position"] == "Attack")
    &
    (df["minutes_played"] >= MINUTES_THRESHOLD)
)

df.loc[mask, "att_finishing_delta_per_90"] = (
    (
        df.loc[mask, GOALS]
        -
        df.loc[mask, XG]
    )
    /
    (
        df.loc[mask, MINUTES]
        / 90
    )
)


# ------------------------------------------------------------
# ATTACK DRIBBLE SUCCESS
# ------------------------------------------------------------

df["att_dribble_success_pct"] = np.nan

dribble_attempts = (
    df[SUCCESSFUL_DRIBBLES]
    +
    df[UNSUCCESSFUL_DRIBBLES]
)

mask = (
    (df["position"] == "Attack")
    &
    (dribble_attempts >= 15)
)

df.loc[mask, "att_dribble_success_pct"] = (
    df.loc[mask, SUCCESSFUL_DRIBBLES]
    /
    dribble_attempts.loc[mask]
)


# ------------------------------------------------------------
# MIDFIELD DUEL WIN
# ------------------------------------------------------------

df["mid_ground_duel_win_pct"] = np.nan

mask = (
    (df["position"] == "Midfield")
    &
    (df[GROUND_DUELS] >= 30)
)

df.loc[mask, "mid_ground_duel_win_pct"] = (
    df.loc[mask, GROUND_DUELS_WON]
    /
    df.loc[mask, GROUND_DUELS]
)


# ------------------------------------------------------------
# DEFENDER AERIAL WIN
# ------------------------------------------------------------

df["def_aerial_win_pct"] = np.nan

mask = (
    (df["position"] == "Defender")
    &
    (df[AERIAL_DUELS] >= 20)
)

df.loc[mask, "def_aerial_win_pct"] = (
    df.loc[mask, AERIAL_DUELS_WON]
    /
    df.loc[mask, AERIAL_DUELS]
)


# Clip percentage features

for col in [
    "att_shot_accuracy_pct",
    "att_dribble_success_pct",
    "mid_ground_duel_win_pct",
    "def_aerial_win_pct",
]:

    df[col] = df[col].clip(0, 1)


# ============================================================
# BUILD COMPOSITE INDICES
# ============================================================

print("\nBuilding position-season composite indices...")


def add_position_season_zscore(
    dataframe,
    source_col,
    output_col
):

    # Calculate mean/std within position + season
    grouped = dataframe.groupby(
        ["position", "season"]
    )[source_col]

    means = grouped.transform("mean")
    stds = grouped.transform("std")

    dataframe[output_col] = (
        dataframe[source_col] - means
    ) / stds

    # Avoid infinite values
    dataframe[output_col] = (
        dataframe[output_col]
        .replace([np.inf, -np.inf], np.nan)
    )

    return dataframe


# ============================================================
# ATTACK COMPONENTS
# ============================================================

df["attack_goals_per_90"] = (
    df[GOALS]
    /
    (df[MINUTES] / 90)
)

df["attack_xg_per_90"] = (
    df[XG]
    /
    (df[MINUTES] / 90)
)

df["attack_shots_per_90_raw"] = (
    df[SHOTS]
    /
    (df[MINUTES] / 90)
)


# Z-SCORES

attack_components = []

for source, zname in [
    (
        "attack_goals_per_90",
        "z_attack_goals"
    ),
    (
        "attack_xg_per_90",
        "z_attack_xg"
    ),
    (
        "attack_shots_per_90_raw",
        "z_attack_shots"
    ),
    (
        "att_shot_accuracy_pct",
        "z_attack_accuracy"
    ),
    (
        "att_finishing_delta_per_90",
        "z_attack_finishing"
    ),
]:

    df = add_position_season_zscore(
        df,
        source,
        zname
    )

    attack_components.append(zname)


df["attack_index"] = (
    df[attack_components]
    .mean(axis=1, skipna=True)
)


# ============================================================
# CREATION INDEX
# ============================================================
#
# We use the available creation features from the existing
# model. Pass accuracy is not available in the source data,
# so it is not invented or substituted.
# ============================================================

creation_components = []

for source, zname in [
    (
        "expected_assists_per_90",
        "z_creation_xa"
    ),
    (
        "assists_per_90",
        "z_creation_assists"
    ),
    (
        "midfield_key_passes_per_90",
        "z_creation_key_passes"
    ),
    (
        "midfield_through_balls_per_90",
        "z_creation_through_balls"
    ),
]:

    df = add_position_season_zscore(
        df,
        source,
        zname
    )

    creation_components.append(zname)


df["creation_index"] = (
    df[creation_components]
    .mean(axis=1, skipna=True)
)


# ============================================================
# DEFENSE INDEX
# ============================================================

defense_components = []

for source, zname in [
    (
        "defender_tackles_won_per_90",
        "z_def_tackles"
    ),
    (
        "defender_interceptions_per_90",
        "z_def_interceptions"
    ),
    (
        "defender_clearances_per_90",
        "z_def_clearances"
    ),
    (
        "defender_aerial_duels_won_per_90",
        "z_def_aerial"
    ),
    (
        "def_aerial_win_pct",
        "z_def_aerial_pct"
    ),
]:

    df = add_position_season_zscore(
        df,
        source,
        zname
    )

    defense_components.append(zname)


df["defense_index"] = (
    df[defense_components]
    .mean(axis=1, skipna=True)
)


# ============================================================
# GK INDEX
# ============================================================

gk_components = []

for source, zname in [
    (
        "goalkeeper_saves_per_90",
        "z_gk_saves"
    ),
    (
        "goalkeeper_goals_prevented_per_90",
        "z_gk_goals_prevented"
    ),
    (
        "goalkeeper_clean_sheet_pct",
        "z_gk_clean_sheet"
    ),
]:

    df = add_position_season_zscore(
        df,
        source,
        zname
    )

    gk_components.append(zname)


df["gk_index"] = (
    df[gk_components]
    .mean(axis=1, skipna=True)
)


# ============================================================
# ONLY KEEP INDEX FOR RELEVANT POSITION
# ============================================================

df.loc[
    df["position"] != "Attack",
    "attack_index"
] = np.nan

df.loc[
    ~df["position"].isin(
        ["Attack", "Midfield"]
    ),
    "creation_index"
] = np.nan

df.loc[
    df["position"] != "Defender",
    "defense_index"
] = np.nan

df.loc[
    df["position"] != "Goalkeeper",
    "gk_index"
] = np.nan


# ============================================================
# CHECK INDEX COVERAGE
# ============================================================

print("\nComposite index coverage:")

for col in [
    "attack_index",
    "creation_index",
    "defense_index",
    "gk_index",
]:

    print(
        f"{col:25s}"
        f"{df[col].notna().sum():4d} / {len(df)}"
    )


# ============================================================
# APPLY 450-MINUTE RULE
# ============================================================

PER90_FEATURES = [
    col
    for col in BASE_FEATURES
    if "_per_90" in col
]

PER90_FEATURES.append(
    "att_finishing_delta_per_90"
)


def apply_450_rule(data):

    data = data.copy()

    low_minutes = (
        data["minutes_played"]
        < MINUTES_THRESHOLD
    )

    for col in PER90_FEATURES:

        if col in data.columns:

            data.loc[
                low_minutes,
                col
            ] = np.nan

    return data


# ============================================================
# RUN ONE FOLD
# ============================================================

def run_fold(
    train_seasons,
    validation_season,
    experiment
):

    train = df[
        df["season"].isin(train_seasons)
    ].copy()

    val = df[
        df["season"] == validation_season
    ].copy()

    train = apply_450_rule(train)
    val = apply_450_rule(val)

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    if experiment == "current":

        features = BASE_FEATURES.copy()

    elif experiment == "e2":

        features = (
            BASE_FEATURES
            +
            E2_FEATURES
        )

    elif experiment == "e3":

        features = (
            BASE_FEATURES
            +
            E2_FEATURES
            +
            [
                "attack_index",
                "creation_index",
                "defense_index",
                "gk_index",
            ]
        )

    else:

        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    # --------------------------------------------------------
    # X / y
    # --------------------------------------------------------

    X_train = train[features].copy()
    X_val = val[features].copy()

    y_train = train[TARGET].copy()

    # --------------------------------------------------------
    # TRAIN-ONLY MEDIAN IMPUTATION
    # --------------------------------------------------------

    medians = X_train.median(
        numeric_only=True
    )

    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)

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
        "experiment": experiment,
        "validation_season": validation_season,
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "improvement_pct": improvement,
    }


# ============================================================
# ROLLING VALIDATION
# ============================================================

folds = [
    ([2020], 2021),
    ([2020, 2021], 2022),
    ([2020, 2021, 2022], 2023),
]


results = []


# ============================================================
# TEST CURRENT / E2 / E3
# ============================================================

for experiment in [
    "current",
    "e2",
    "e3",
]:

    print("\n")
    print("=" * 70)

    if experiment == "current":
        print(
            "EXPERIMENT: CURRENT MODEL"
        )

    elif experiment == "e2":
        print(
            "EXPERIMENT: E2+ EFFICIENCY"
        )

    else:
        print(
            "EXPERIMENT: E3 COMPOSITE INDICES"
        )

    print("=" * 70)

    for train_seasons, val_season in folds:

        result = run_fold(
            train_seasons,
            val_season,
            experiment
        )

        results.append(result)

        print(
            f"\nValidation {val_season}"
            f"\nModel MAE: "
            f"€{result['model_mae']:,.0f}"
            f"\nBaseline MAE: "
            f"€{result['baseline_mae']:,.0f}"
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
    "/data/processed/e3_composite_results.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved results to:")
print(OUTPUT_PATH)

print("\n2024-25 TEST SET WAS NOT USED.")