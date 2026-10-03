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

CLUB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "club_context_features_2020_2024.csv"
)


# ============================================================
# CONFIG
# ============================================================

TARGET = "log_value_change"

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


CLUB_FEATURES = [
    "club_points_per_game",
    "club_goal_difference_per_game",
    "club_goals_scored_per_game",
    "club_goals_conceded_per_game",
    "club_win_rate",
    "club_european_games",
    "club_european_flag",
]


# ============================================================
# MODEL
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
# LOAD
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

base = pd.read_csv(BASE_PATH)
club = pd.read_csv(CLUB_PATH)

print(
    f"Base: {base.shape}"
)

print(
    f"Club context: {club.shape}"
)


# ============================================================
# MERGE
# ============================================================

df = base.merge(
    club[
        [
            "player_name",
            "season"
        ]
        + CLUB_FEATURES
    ],
    on=[
        "player_name",
        "season"
    ],
    how="left",
    validate="one_to_one",
)

print(
    f"Merged: {df.shape}"
)


# ============================================================
# TARGET
# ============================================================

if TARGET not in df.columns:

    df[TARGET] = np.log(
        df["next_market_value_eur"]
        /
        df["current_market_value_eur"]
    )


# ============================================================
# 450-MINUTE RULE
# ============================================================

PER90_COLUMNS = [
    c
    for c in BASE_FEATURES
    if "_per_90" in c
]

for col in PER90_COLUMNS:

    if col in df.columns:

        df.loc[
            df["minutes_played"] < 450,
            col
        ] = np.nan


# ============================================================
# VALIDATION
# ============================================================

def run_experiment(
    features,
    name
):

    print("\n")
    print("=" * 70)
    print(name)
    print("=" * 70)

    results = []

    for validation_season in [
        2021,
        2022,
        2023
    ]:

        train = df[
            df["season"]
            <
            validation_season
        ].copy()

        valid = df[
            df["season"]
            ==
            validation_season
        ].copy()


        train = train[
            train[TARGET].notna()
        ]

        valid = valid[
            valid[TARGET].notna()
        ]


        X_train = train[
            features
        ]

        X_valid = valid[
            features
        ]

        y_train = train[
            TARGET
        ].values

        y_valid = valid[
            TARGET
        ].values


        # ----------------------------------------------------
        # Training-only imputation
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
        # Train RF
        # ----------------------------------------------------

        model = make_model()

        model.fit(
            X_train_imp,
            y_train
        )


        pred_log = model.predict(
            X_valid_imp
        )


        # ----------------------------------------------------
        # Convert back to market value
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
            np.exp(pred_log)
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


        # ----------------------------------------------------
        # Naive baseline
        # ----------------------------------------------------

        baseline_mae = mean_absolute_error(
            actual_mv,
            current_mv
        )

        improvement = (
            1
            -
            mae / baseline_mae
        ) * 100


        results.append({

            "season":
                validation_season,

            "mae":
                mae,

            "rmse":
                rmse,

            "baseline_mae":
                baseline_mae,

            "improvement":
                improvement,

            "n":
                len(valid)
        })


        print(
            f"{validation_season}: "
            f"MAE €{mae:,.0f} | "
            f"RMSE €{rmse:,.0f} | "
            f"Baseline €{baseline_mae:,.0f} | "
            f"Improvement {improvement:.2f}%"
        )


    results = pd.DataFrame(
        results
    )


    print(
        "\nMEAN:"
    )

    print(
        f"Mean MAE: "
        f"€{results['mae'].mean():,.0f}"
    )

    print(
        f"Mean RMSE: "
        f"€{results['rmse'].mean():,.0f}"
    )

    print(
        f"Mean improvement: "
        f"{results['improvement'].mean():.2f}%"
    )


    return results


# ============================================================
# COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("CLUB FEATURE COVERAGE")
print("=" * 70)

for feature in CLUB_FEATURES:

    coverage = (
        df[feature]
        .notna()
        .mean()
        * 100
    )

    print(
        f"{feature:40s}"
        f"{coverage:6.2f}%"
    )


# ============================================================
# BASE
# ============================================================

base_results = run_experiment(
    BASE_FEATURES,
    "EXPERIMENT 1 — BASE 41 FEATURES"
)


# ============================================================
# BASE + CLUB CONTEXT
# ============================================================

club_results = run_experiment(
    BASE_FEATURES + CLUB_FEATURES,
    "EXPERIMENT 2 — BASE + CLUB CONTEXT"
)


# ============================================================
# COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

base_mae = (
    base_results["mae"].mean()
)

club_mae = (
    club_results["mae"].mean()
)

difference = (
    base_mae
    -
    club_mae
)

relative = (
    difference
    /
    base_mae
) * 100


print(
    f"BASE mean MAE:       "
    f"€{base_mae:,.0f}"
)

print(
    f"CLUB mean MAE:       "
    f"€{club_mae:,.0f}"
)

print(
    f"MAE difference:      "
    f"€{difference:,.0f}"
)

print(
    f"Relative improvement:"
    f" {relative:.2f}%"
)


if relative > 0:

    print(
        "\nRESULT: Club context improved "
        "the model."
    )

elif relative < 0:

    print(
        "\nRESULT: Club context worsened "
        "the model."
    )

else:

    print(
        "\nRESULT: No change."
    )


print(
    "\n2024 was NOT used in model selection."
)