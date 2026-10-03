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

PROJECT_ROOT = Path(
    f"{_REPO_ROOT}"
)

BASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)

TRANSFER_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transfer_history_features_2020_2024.csv"
)


# ============================================================
# CONFIG
# ============================================================

TARGET = "log_value_change"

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


TRANSFER_FEATURES = [
    "previous_transfer_fee",
    "previous_transfer_market_value",
    "years_since_previous_transfer",
    "number_of_previous_transfers",
]


SEASONS = [2020, 2021, 2022, 2023, 2024]


# ============================================================
# RANDOM FOREST
# ============================================================

def make_model():

    return RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

base = pd.read_csv(BASE_PATH)
transfer = pd.read_csv(TRANSFER_PATH)

print(
    f"Base dataset:     {base.shape}"
)

print(
    f"Transfer dataset: {transfer.shape}"
)


# ============================================================
# MERGE
# ============================================================

merge_cols = [
    "player_name",
    "season",
]

transfer_subset = transfer[
    merge_cols + TRANSFER_FEATURES
].copy()

df = base.merge(
    transfer_subset,
    on=merge_cols,
    how="left",
    validate="one_to_one",
)

print(
    f"Merged dataset:   {df.shape}"
)


# ============================================================
# CHECK TARGET
# ============================================================

if TARGET not in df.columns:

    if (
        "current_market_value_eur" in df.columns
        and "next_market_value_eur" in df.columns
    ):

        df[TARGET] = np.log(
            df["next_market_value_eur"]
            /
            df["current_market_value_eur"]
        )

    else:

        raise ValueError(
            f"Target '{TARGET}' not found."
        )


# ============================================================
# 450-MINUTE STABILITY RULE
# ============================================================

PER90_COLUMNS = [
    col
    for col in BASE_FEATURES
    if "_per_90" in col
]

for col in PER90_COLUMNS:

    if col in df.columns:

        df.loc[
            df["minutes_played"] < 450,
            col
        ] = np.nan


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def run_experiment(
    feature_columns,
    experiment_name,
):

    print("\n")
    print("=" * 70)
    print(experiment_name)
    print("=" * 70)

    results = []

    for validation_season in [2021, 2022, 2023]:

        train = df[
            df["season"] < validation_season
        ].copy()

        valid = df[
            df["season"] == validation_season
        ].copy()

        # Keep only rows with target
        train = train[
            train[TARGET].notna()
        ].copy()

        valid = valid[
            valid[TARGET].notna()
        ].copy()

        X_train = train[
            feature_columns
        ].copy()

        X_valid = valid[
            feature_columns
        ].copy()

        y_train = train[
            TARGET
        ].values

        y_valid = valid[
            TARGET
        ].values

        # ----------------------------------------------------
        # Median imputation fitted ONLY on training data
        # ----------------------------------------------------

        imputer = SimpleImputer(
            strategy="median"
        )

        X_train_imp = imputer.fit_transform(
            X_train
        )

        X_valid_imp = imputer.transform(
            X_valid
        )

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model = make_model()

        model.fit(
            X_train_imp,
            y_train
        )

        pred_log_change = model.predict(
            X_valid_imp
        )

        # ----------------------------------------------------
        # Convert back to EUR market value
        # ----------------------------------------------------

        current_mv = valid[
            "current_market_value_eur"
        ].values

        actual_mv = valid[
            "next_market_value_eur"
        ].values

        predicted_mv = (
            current_mv
            *
            np.exp(
                pred_log_change
            )
        )

        mae = mean_absolute_error(
            actual_mv,
            predicted_mv
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_mv,
                predicted_mv
            )
        )

        # Current-value baseline
        baseline_pred = current_mv

        baseline_mae = mean_absolute_error(
            actual_mv,
            baseline_pred
        )

        improvement = (
            1
            -
            mae / baseline_mae
        ) * 100

        results.append({
            "validation_season":
                validation_season,

            "mae":
                mae,

            "rmse":
                rmse,

            "baseline_mae":
                baseline_mae,

            "improvement_pct":
                improvement,

            "n":
                len(valid),
        })

        print(
            f"{validation_season}: "
            f"MAE €{mae:,.0f} | "
            f"RMSE €{rmse:,.0f} | "
            f"Baseline €{baseline_mae:,.0f} | "
            f"Improvement {improvement:.2f}%"
        )

    results_df = pd.DataFrame(
        results
    )

    print(
        "\nMEAN:"
    )

    print(
        f"Mean MAE: "
        f"€{results_df['mae'].mean():,.0f}"
    )

    print(
        f"Mean RMSE: "
        f"€{results_df['rmse'].mean():,.0f}"
    )

    print(
        f"Mean baseline MAE: "
        f"€{results_df['baseline_mae'].mean():,.0f}"
    )

    print(
        f"Mean improvement: "
        f"{results_df['improvement_pct'].mean():.2f}%"
    )

    return results_df


# ============================================================
# FEATURE COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("TRANSFER FEATURE COVERAGE")
print("=" * 70)

for feature in TRANSFER_FEATURES:

    coverage = (
        df[feature]
        .notna()
        .mean()
        * 100
    )

    print(
        f"{feature:40s} "
        f"{coverage:6.2f}%"
    )


# ============================================================
# EXPERIMENT 1 — BASE
# ============================================================

base_results = run_experiment(
    BASE_FEATURES,
    "EXPERIMENT 1 — BASE 41 FEATURES"
)


# ============================================================
# EXPERIMENT 2 — BASE + TRANSFER HISTORY
# ============================================================

extended_features = (
    BASE_FEATURES
    +
    TRANSFER_FEATURES
)

transfer_results = run_experiment(
    extended_features,
    "EXPERIMENT 2 — BASE + 4 TRANSFER HISTORY FEATURES"
)


# ============================================================
# COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

base_mean = (
    base_results["mae"].mean()
)

transfer_mean = (
    transfer_results["mae"].mean()
)

difference = (
    base_mean
    -
    transfer_mean
)

relative_change = (
    difference
    /
    base_mean
) * 100

print(
    f"BASE mean MAE:             "
    f"€{base_mean:,.0f}"
)

print(
    f"TRANSFER mean MAE:         "
    f"€{transfer_mean:,.0f}"
)

print(
    f"Absolute MAE difference:    "
    f"€{difference:,.0f}"
)

print(
    f"Relative improvement:       "
    f"{relative_change:.2f}%"
)


if relative_change > 0:

    print(
        "\nRESULT: Transfer history improved "
        "the model."
    )

elif relative_change < 0:

    print(
        "\nRESULT: Transfer history worsened "
        "the model."
    )

else:

    print(
        "\nRESULT: No change."
    )


print(
    "\n2024 was NOT used in model selection."
)