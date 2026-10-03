import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)

SEED = 42

FOLDS = {
    2021: [2020],
    2022: [2020, 2021],
    2023: [2020, 2021, 2022],
}

LOCKED_SEASON = 2024


# Official finalized 41 features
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

    # Context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


assert len(FEATURES) == 41


# ============================================================
# MODEL
# ============================================================

def make_rf():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(
            n_estimators=500,
            max_features=0.5,
            min_samples_leaf=10,
            random_state=SEED,
            n_jobs=-1,
        )
    )


# ============================================================
# METRICS
# ============================================================

def metrics(y_true, pred):

    mae = mean_absolute_error(
        y_true,
        pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            pred
        )
    )

    return mae, rmse


# ============================================================
# LOAD
# ============================================================

print("=" * 80)
print("DIRECT FUTURE MARKET VALUE EXPERIMENT")
print("=" * 80)

df = pd.read_csv(DATA_FILE)

print("\nDataset:", DATA_FILE)
print("Shape:", df.shape)

required = FEATURES + [
    "season",
    "player_name",
    "current_market_value_eur",
    "next_market_value_eur",
    "log_value_change",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(
        "Missing columns:\n"
        + "\n".join(missing)
    )


df["season"] = pd.to_numeric(
    df["season"],
    errors="coerce"
)

df["current_market_value_eur"] = pd.to_numeric(
    df["current_market_value_eur"],
    errors="coerce"
)

df["next_market_value_eur"] = pd.to_numeric(
    df["next_market_value_eur"],
    errors="coerce"
)

df["log_value_change"] = pd.to_numeric(
    df["log_value_change"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "season",
        "current_market_value_eur",
        "next_market_value_eur",
        "log_value_change",
    ]
).copy()


# ============================================================
# CREATE DIRECT TARGET
# ============================================================

# We predict:
#
# log(next_market_value_eur)
#
# rather than:
#
# log(next_market_value / current_market_value)

df["log_next_value"] = np.log(
    df["next_market_value_eur"]
)

print(
    "\nTarget comparison:"
)

print(
    "Current target: "
    "log(next/current)"
)

print(
    "New target:     "
    "log(next_market_value)"
)


# ============================================================
# LOCK CHECK
# ============================================================

print("\nSeason counts:")

print(
    df.groupby("season")
      .size()
      .to_string()
)

print(
    "\n2024 remains locked:"
)

print(
    "2024 rows:",
    len(df[df["season"] == LOCKED_SEASON])
)


# ============================================================
# ROLLING VALIDATION
# ============================================================

fold_results = []
prediction_frames = []


for validation_year, train_seasons in FOLDS.items():

    print("\n")
    print("=" * 80)
    print(
        f"VALIDATION YEAR: {validation_year}"
    )
    print("=" * 80)

    train = df[
        df["season"].isin(train_seasons)
    ].copy()

    valid = df[
        df["season"] == validation_year
    ].copy()

    print(
        "Train:",
        len(train),
        "rows"
    )

    print(
        "Validation:",
        len(valid),
        "rows"
    )

    print(
        "Train seasons:",
        sorted(train["season"].unique())
    )

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    X_train = train[FEATURES]
    X_valid = valid[FEATURES]

    # Existing official target
    y_log_change_train = (
        train["log_value_change"]
        .to_numpy()
    )

    # NEW DIRECT TARGET
    y_log_value_train = (
        train["log_next_value"]
        .to_numpy()
    )

    # Validation truth
    y_actual = (
        valid["next_market_value_eur"]
        .to_numpy()
    )

    current_value = (
        valid["current_market_value_eur"]
        .to_numpy()
    )

    # --------------------------------------------------------
    # NAIVE
    # --------------------------------------------------------

    naive_pred = current_value.copy()

    # --------------------------------------------------------
    # MODEL A
    # Existing official RF
    #
    # Predict log(next/current)
    # --------------------------------------------------------

    print(
        "\nTraining existing RF "
        "(log change)..."
    )

    rf_change = make_rf()

    rf_change.fit(
        X_train,
        y_log_change_train
    )

    pred_log_change = rf_change.predict(
        X_valid
    )

    pred_change_value = (
        current_value
        * np.exp(pred_log_change)
    )

    # --------------------------------------------------------
    # MODEL B
    # New direct-value RF
    #
    # Predict log(next value)
    # --------------------------------------------------------

    print(
        "Training direct-value RF "
        "(log next value)..."
    )

    rf_direct = make_rf()

    rf_direct.fit(
        X_train,
        y_log_value_train
    )

    pred_log_value = rf_direct.predict(
        X_valid
    )

    pred_direct_value = np.exp(
        pred_log_value
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    naive_mae, naive_rmse = metrics(
        y_actual,
        naive_pred
    )

    change_mae, change_rmse = metrics(
        y_actual,
        pred_change_value
    )

    direct_mae, direct_rmse = metrics(
        y_actual,
        pred_direct_value
    )

    print("\nRESULTS")

    print(
        f"Naive current value:"
        f"   MAE €{naive_mae:,.0f}"
        f"   RMSE €{naive_rmse:,.0f}"
    )

    print(
        f"Existing RF:"
        f"             MAE €{change_mae:,.0f}"
        f"   RMSE €{change_rmse:,.0f}"
    )

    print(
        f"Direct-value RF:"
        f"         MAE €{direct_mae:,.0f}"
        f"   RMSE €{direct_rmse:,.0f}"
    )

    # --------------------------------------------------------
    # IMPROVEMENT
    # --------------------------------------------------------

    improvement_vs_existing = (
        (change_mae - direct_mae)
        / change_mae
    )

    improvement_vs_naive = (
        (naive_mae - direct_mae)
        / naive_mae
    )

    print(
        f"\nDirect vs existing RF:"
        f" {improvement_vs_existing:+.2%}"
    )

    print(
        f"Direct vs naive:"
        f" {improvement_vs_naive:+.2%}"
    )

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    fold_pred = valid[
        [
            "season",
            "player_name",
            "current_market_value_eur",
            "next_market_value_eur",
            "age",
            "position",
        ]
    ].copy()

    fold_pred["naive_prediction"] = (
        naive_pred
    )

    fold_pred["rf_change_prediction"] = (
        pred_change_value
    )

    fold_pred["direct_value_prediction"] = (
        pred_direct_value
    )

    fold_pred["rf_change_error"] = (
        np.abs(
            y_actual
            - pred_change_value
        )
    )

    fold_pred["direct_value_error"] = (
        np.abs(
            y_actual
            - pred_direct_value
        )
    )

    prediction_frames.append(
        fold_pred
    )

    # --------------------------------------------------------
    # STORE
    # --------------------------------------------------------

    fold_results.append({
        "season": validation_year,

        "naive_mae": naive_mae,
        "rf_change_mae": change_mae,
        "direct_value_mae": direct_mae,

        "naive_rmse": naive_rmse,
        "rf_change_rmse": change_rmse,
        "direct_value_rmse": direct_rmse,

        "direct_vs_rf_improvement":
            improvement_vs_existing,

        "direct_vs_naive_improvement":
            improvement_vs_naive,

        "n_train": len(train),
        "n_validation": len(valid),
    })


# ============================================================
# SUMMARY
# ============================================================

results = pd.DataFrame(
    fold_results
)

print("\n")
print("=" * 80)
print("ROLLING VALIDATION SUMMARY")
print("=" * 80)

print(
    results.to_string(
        index=False
    )
)


# ============================================================
# MEAN MAE
# ============================================================

mean_naive = results[
    "naive_mae"
].mean()

mean_change = results[
    "rf_change_mae"
].mean()

mean_direct = results[
    "direct_value_mae"
].mean()

mean_change_rmse = results[
    "rf_change_rmse"
].mean()

mean_direct_rmse = results[
    "direct_value_rmse"
].mean()


print("\n")
print("=" * 80)
print("MEAN PERFORMANCE")
print("=" * 80)

print(
    f"Naive current value:"
    f" €{mean_naive:,.0f}"
)

print(
    f"Existing RF:"
    f"             €{mean_change:,.0f}"
)

print(
    f"Direct-value RF:"
    f"         €{mean_direct:,.0f}"
)

print(
    f"\nExisting RF RMSE:"
    f"         €{mean_change_rmse:,.0f}"
)

print(
    f"Direct-value RF RMSE:"
    f"     €{mean_direct_rmse:,.0f}"
)


# ============================================================
# IMPROVEMENT
# ============================================================

overall_improvement = (
    (mean_change - mean_direct)
    / mean_change
)

print("\n")
print("=" * 80)
print("DIRECT-VALUE IMPROVEMENT")
print("=" * 80)

print(
    f"MAE improvement vs "
    f"existing RF: "
    f"{overall_improvement:+.2%}"
)

print(
    f"Absolute MAE change: "
    f"€{mean_change - mean_direct:,.0f}"
)


# ============================================================
# FOLD-BY-FOLD
# ============================================================

print("\nFold-by-fold improvement:")

print(
    results[
        [
            "season",
            "rf_change_mae",
            "direct_value_mae",
            "direct_vs_rf_improvement",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# SIMPLE DECISION
# ============================================================

print("\n")
print("=" * 80)
print("EXPERIMENT RESULT")
print("=" * 80)

fold_wins = (
    results[
        "direct_value_mae"
    ]
    < results[
        "rf_change_mae"
    ]
).sum()

print(
    f"Direct-value RF wins "
    f"{fold_wins}/3 validation folds."
)

if overall_improvement >= 0.015:

    print(
        "\n>>> STRONG RESULT:"
        "\nDirect-value prediction "
        "improves MAE by >= 1.5%."
    )

elif overall_improvement > 0:

    print(
        "\n>>> SMALL IMPROVEMENT:"
        "\nDirect-value prediction "
        "beats the existing RF, "
        "but by <1.5%."
    )

else:

    print(
        "\n>>> NO IMPROVEMENT:"
        "\nDirect-value prediction "
        "does not beat the existing RF."
    )


# ============================================================
# SAVE
# ============================================================

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

pred_file = (
    ROOT
    / "data"
    / "processed"
    / "direct_value_predictions.csv"
)

summary_file = (
    ROOT
    / "data"
    / "processed"
    / "direct_value_summary.csv"
)

predictions.to_csv(
    pred_file,
    index=False
)

results.to_csv(
    summary_file,
    index=False
)

print("\nSaved:")

print(pred_file)
print(summary_file)

print("\n2024 was NOT used for model selection.")
print("DONE.")