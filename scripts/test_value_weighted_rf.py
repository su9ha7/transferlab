import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(
    f"{_REPO_ROOT}"
)

# IMPORTANT:
# This is the same dataset used for our finalized RF experiments.
DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)

SEED = 42


# ============================================================
# FEATURES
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

    # Existing context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(DATA_FILE)

print("=" * 70)
print("VALUE-WEIGHTED RANDOM FOREST")
print("=" * 70)

print(f"Dataset: {df.shape}")
print(f"Features requested: {len(FEATURES)}")


# ============================================================
# VERIFY SCHEMA
# ============================================================

missing_features = [
    col for col in FEATURES
    if col not in df.columns
]

if missing_features:
    print("\nMISSING FEATURES:")
    for col in missing_features:
        print("  ", col)

    raise ValueError(
        "The context dataset does not contain the expected RF features."
    )

print("All 41 RF features found.")


# ============================================================
# CREATE TARGET IF NECESSARY
# ============================================================

required_market_columns = [
    "current_market_value_eur",
    "next_market_value_eur",
]

missing_market = [
    col for col in required_market_columns
    if col not in df.columns
]

if missing_market:
    raise ValueError(
        f"Missing market-value columns: {missing_market}"
    )


if "log_value_change" not in df.columns:

    df["log_value_change"] = np.log(
        df["next_market_value_eur"]
        / df["current_market_value_eur"]
    )


# Remove invalid values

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
# SORT
# ============================================================

df["season"] = pd.to_numeric(
    df["season"],
    errors="coerce"
)

df = df.sort_values(
    ["season", "player_name"]
).reset_index(drop=True)


print(f"Usable rows: {len(df)}")
print(
    "Seasons:",
    sorted(df["season"].dropna().unique())
)


# ============================================================
# 450-MINUTE STABILITY RULE
# ============================================================

PER90_FEATURES = [
    feature
    for feature in FEATURES
    if "_per_90" in feature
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
# VALUE WEIGHTS
# ============================================================

def make_weights(
    market_values,
    alpha
):

    values = np.asarray(
        market_values,
        dtype=float
    )

    # Current market value ^ alpha
    weights = np.power(
        values,
        alpha
    )

    # Prevent a tiny number of expensive players
    # from dominating training.
    cap = np.nanpercentile(
        weights,
        99
    )

    weights = np.minimum(
        weights,
        cap
    )

    # Normalize mean weight to 1
    weights = (
        weights
        / np.mean(weights)
    )

    return weights


# ============================================================
# MODEL
# ============================================================

def train_model(
    X_train,
    y_train,
    sample_weight
):

    model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=SEED,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
    )

    return model


# ============================================================
# ROLLING VALIDATION
# ============================================================

FOLDS = [
    (2021, [2020]),
    (2022, [2020, 2021]),
    (2023, [2020, 2021, 2022]),
]


ALPHAS = [
    0.00,
    0.25,
    0.50,
    0.75,
    1.00,
]


all_results = []


for alpha in ALPHAS:

    print("\n")
    print("=" * 70)
    print(f"ALPHA = {alpha}")
    print("=" * 70)

    fold_results = []


    for validation_season, train_seasons in FOLDS:

        print(
            f"\nRunning fold: "
            f"train={train_seasons} "
            f"validate={validation_season}"
        )


        # ----------------------------------------------------
        # SPLIT
        # ----------------------------------------------------

        train = df[
            df["season"].isin(train_seasons)
        ].copy()

        val = df[
            df["season"] == validation_season
        ].copy()


        # ----------------------------------------------------
        # 450-MINUTE RULE
        # ----------------------------------------------------

        train = apply_low_minute_rule(
            train
        )

        val = apply_low_minute_rule(
            val
        )


        # ----------------------------------------------------
        # X / Y
        # ----------------------------------------------------

        X_train = train[
            FEATURES
        ].copy()

        X_val = val[
            FEATURES
        ].copy()

        y_train = train[
            "log_value_change"
        ].values


        # ----------------------------------------------------
        # IMPUTATION
        # TRAIN ONLY
        # ----------------------------------------------------

        imputer = SimpleImputer(
            strategy="median"
        )

        X_train = imputer.fit_transform(
            X_train
        )

        X_val = imputer.transform(
            X_val
        )


        # ----------------------------------------------------
        # VALUE WEIGHTS
        # ----------------------------------------------------

        weights = make_weights(
            train[
                "current_market_value_eur"
            ].values,
            alpha,
        )


        effective_sample_size = (
            weights.sum() ** 2
            / np.sum(weights ** 2)
        )


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model = train_model(
            X_train,
            y_train,
            weights,
        )


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        predicted_log_change = model.predict(
            X_val
        )

        predicted_value = (
            val[
                "current_market_value_eur"
            ].values
            * np.exp(
                predicted_log_change
            )
        )

        actual_value = val[
            "next_market_value_eur"
        ].values


        # ----------------------------------------------------
        # MODEL METRICS
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # NAIVE CURRENT-VALUE BASELINE
        # ----------------------------------------------------

        baseline_prediction = val[
            "current_market_value_eur"
        ].values

        baseline_mae = mean_absolute_error(
            actual_value,
            baseline_prediction
        )


        improvement = (
            1
            - mae / baseline_mae
        ) * 100


        # ----------------------------------------------------
        # SAVE RESULT
        # ----------------------------------------------------

        result = {

            "alpha":
                alpha,

            "season":
                validation_season,

            "train_rows":
                len(train),

            "val_rows":
                len(val),

            "mae":
                mae,

            "rmse":
                rmse,

            "baseline_mae":
                baseline_mae,

            "improvement_pct":
                improvement,

            "effective_sample_size":
                effective_sample_size,

            "max_weight":
                weights.max(),
        }


        fold_results.append(result)
        all_results.append(result)


        print(
            f"  MAE: "
            f"€{mae:,.0f}"
        )

        print(
            f"  Improvement: "
            f"{improvement:.3f}%"
        )

        print(
            f"  Effective sample size: "
            f"{effective_sample_size:,.1f}"
        )

        print(
            f"  Max weight: "
            f"{weights.max():.2f}"
        )


    # --------------------------------------------------------
    # ALPHA SUMMARY
    # --------------------------------------------------------

    alpha_df = pd.DataFrame(
        fold_results
    )

    print("\nALPHA SUMMARY")

    print(
        f"  Mean MAE: "
        f"€{alpha_df['mae'].mean():,.0f}"
    )

    print(
        f"  Mean improvement: "
        f"{alpha_df['improvement_pct'].mean():.3f}%"
    )

    print(
        f"  Mean ESS: "
        f"{alpha_df['effective_sample_size'].mean():,.1f}"
    )


# ============================================================
# FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(
    all_results
)


summary = (
    results_df
    .groupby("alpha")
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

        mean_ess=(
            "effective_sample_size",
            "mean"
        ),

        max_weight=(
            "max_weight",
            "max"
        ),
    )
    .reset_index()
)


print("\n")
print("=" * 70)
print("FINAL VALUE-WEIGHTING COMPARISON")
print("=" * 70)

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
                f"{x:.3f}%",

            "mean_ess":
                lambda x:
                f"{x:,.1f}",

            "max_weight":
                lambda x:
                f"{x:.2f}",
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
    / "value_weighted_rf_results.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

print("\nSaved:")
print(output_file)