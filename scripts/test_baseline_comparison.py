import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

BASE = f"{_REPO_ROOT}/data/processed"

SOURCE_FILE = BASE + "/ml_ready_dataset_per90_enriched.csv"
CONTEXT_FILE = BASE + "/claude_style_features_context.csv"

OUTPUT_FILE = BASE + "/baseline_comparison_results.csv"


# ============================================================
# LOAD DATA
# ============================================================

source = pd.read_csv(SOURCE_FILE)
context = pd.read_csv(CONTEXT_FILE)

print("Source shape:", source.shape)
print("Context shape:", context.shape)


# ============================================================
# PREPARE DATA
# ============================================================

df = context.copy()

df["season_num"] = pd.to_numeric(
    df["season"],
    errors="coerce"
)

df = df.sort_values(
    ["player_name", "season_num"]
).reset_index(drop=True)


# ============================================================
# FEATURES
# ============================================================

features = [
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


target = "log_value_change"


# ============================================================
# CHECK COLUMNS
# ============================================================

required = features + [
    target,
    "next_market_value_eur",
    "season_num",
    "player_name",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    print("\nMissing columns:")
    print(missing)
    raise ValueError(
        "Required columns are missing."
    )


print("\nFeature count:", len(features))


# ============================================================
# FOLDS
# ============================================================

folds = [
    {
        "name": "2021",
        "train_seasons": [2020],
        "val_season": 2021,
    },
    {
        "name": "2022",
        "train_seasons": [2020, 2021],
        "val_season": 2022,
    },
    {
        "name": "2023",
        "train_seasons": [2020, 2021, 2022],
        "val_season": 2023,
    },
]


# ============================================================
# STORAGE
# ============================================================

results = []


# ============================================================
# RUN FOLDS
# ============================================================

for fold in folds:

    print("\n")
    print("#" * 70)
    print("FOLD:", fold["name"])
    print("#" * 70)


    # --------------------------------------------------------
    # TRAIN / VALIDATION
    # --------------------------------------------------------

    train = df[
        df["season_num"].isin(
            fold["train_seasons"]
        )
    ].copy()

    val = df[
        df["season_num"] == fold["val_season"]
    ].copy()


    print(
        f"Train rows:      {len(train)}"
    )

    print(
        f"Validation rows: {len(val)}"
    )


    # ========================================================
    # ACTUAL VALUES
    # ========================================================

    actual_value = (
        val["next_market_value_eur"].values
    )

    current_value = (
        val["current_market_value_eur"].values
    )


    # ========================================================
    # 1. CURRENT VALUE BASELINE
    # ========================================================

    current_pred = current_value.copy()

    current_mae = mean_absolute_error(
        actual_value,
        current_pred
    )

    current_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            current_pred
        )
    )


    results.append({
        "fold": fold["name"],
        "model": "current_value",
        "mae": current_mae,
        "rmse": current_rmse,
    })


    print("\nCurrent-value baseline:")
    print(
        f"MAE: €{current_mae:,.0f}"
    )


    # ========================================================
    # 2. GLOBAL DRIFT BASELINE
    # ========================================================
    #
    # Median log change from TRAINING DATA ONLY.
    #
    # ========================================================

    train_log_change = train[target].dropna()

    global_drift = (
        train_log_change.median()
    )

    global_pred = (
        current_value
        * np.exp(global_drift)
    )

    global_mae = mean_absolute_error(
        actual_value,
        global_pred
    )

    global_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            global_pred
        )
    )


    results.append({
        "fold": fold["name"],
        "model": "global_drift",
        "mae": global_mae,
        "rmse": global_rmse,
    })


    print("\nGlobal-drift baseline:")
    print(
        f"Training median log change: "
        f"{global_drift:.4f}"
    )

    print(
        f"MAE: €{global_mae:,.0f}"
    )


    # ========================================================
    # 3. AGE-BUCKET DRIFT BASELINE
    # ========================================================

    # Define age buckets
    def age_bucket(age):

        if pd.isna(age):
            return "unknown"

        if age < 20:
            return "<20"

        elif age < 23:
            return "20-22"

        elif age < 26:
            return "23-25"

        elif age < 29:
            return "26-28"

        elif age < 32:
            return "29-31"

        else:
            return "32+"


    train["age_bucket"] = (
        train["age"]
        .apply(age_bucket)
    )

    val["age_bucket"] = (
        val["age"]
        .apply(age_bucket)
    )


    age_medians = (
        train
        .groupby("age_bucket")[target]
        .median()
    )


    global_fallback = (
        train[target].median()
    )


    age_drift = (
        val["age_bucket"]
        .map(age_medians)
        .fillna(global_fallback)
        .values
    )


    age_pred = (
        current_value
        * np.exp(age_drift)
    )


    age_mae = mean_absolute_error(
        actual_value,
        age_pred
    )

    age_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            age_pred
        )
    )


    results.append({
        "fold": fold["name"],
        "model": "age_bucket_drift",
        "mae": age_mae,
        "rmse": age_rmse,
    })


    print("\nAge-bucket drift:")
    print(
        f"MAE: €{age_mae:,.0f}"
    )


    # ========================================================
    # 4. PREPARE FEATURES FOR ML MODELS
    # ========================================================

    X_train = train[features].copy()
    X_val = val[features].copy()

    y_train = train[target]
    y_val = val[target]


    # --------------------------------------------------------
    # 450-MINUTE STABILITY RULE
    # --------------------------------------------------------

    per90_features = [
        c for c in features
        if "_per_90" in c
    ]

    for col in per90_features:

        X_train.loc[
            train["minutes_played"] < 450,
            col
        ] = np.nan

        X_val.loc[
            val["minutes_played"] < 450,
            col
        ] = np.nan


    # ========================================================
    # 5. RIDGE
    # ========================================================

    ridge = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            Ridge(
                alpha=10.0
            )
        )
    ])


    ridge.fit(
        X_train,
        y_train
    )


    ridge_log_pred = ridge.predict(
        X_val
    )


    ridge_pred = (
        current_value
        * np.exp(ridge_log_pred)
    )


    ridge_mae = mean_absolute_error(
        actual_value,
        ridge_pred
    )

    ridge_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            ridge_pred
        )
    )


    results.append({
        "fold": fold["name"],
        "model": "ridge",
        "mae": ridge_mae,
        "rmse": ridge_rmse,
    })


    print("\nRidge:")
    print(
        f"MAE: €{ridge_mae:,.0f}"
    )


    # ========================================================
    # 6. RANDOM FOREST
    # ========================================================

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = imputer.fit_transform(
        X_train
    )

    X_val_imp = imputer.transform(
        X_val
    )


    rf = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    )


    rf.fit(
        X_train_imp,
        y_train
    )


    rf_log_pred = rf.predict(
        X_val_imp
    )


    rf_pred = (
        current_value
        * np.exp(rf_log_pred)
    )


    rf_mae = mean_absolute_error(
        actual_value,
        rf_pred
    )

    rf_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            rf_pred
        )
    )


    results.append({
        "fold": fold["name"],
        "model": "random_forest",
        "mae": rf_mae,
        "rmse": rf_rmse,
    })


    print("\nRandom Forest:")
    print(
        f"MAE: €{rf_mae:,.0f}"
    )


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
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
    )
    .reset_index()
)


# ============================================================
# BASELINE IMPROVEMENT
# ============================================================

baseline_mae = (
    summary.loc[
        summary["model"] == "current_value",
        "mean_mae"
    ].iloc[0]
)


summary["improvement_pct"] = (
    (
        baseline_mae
        - summary["mean_mae"]
    )
    / baseline_mae
    * 100
)


summary = summary.sort_values(
    "mean_mae"
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n\n")
print("=" * 70)
print("BASELINE COMPARISON")
print("=" * 70)

print(
    summary.to_string(
        index=False
    )
)


print("\n")
print("=" * 70)
print("PER-FOLD RESULTS")
print("=" * 70)

print(
    results_df
    .sort_values(
        ["fold", "mae"]
    )
    .to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:")
print(OUTPUT_FILE)