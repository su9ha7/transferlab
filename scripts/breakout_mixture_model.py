import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.model_selection import StratifiedKFold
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

RANDOM_STATE = 42

BREAKOUT_THRESHOLD = 2.0

MIN_SAMPLES_LEAF = 10
N_ESTIMATORS = 500
MAX_FEATURES = 0.5

FOLDS = [2021, 2022, 2023]

# Claude's suggested threshold:
# >= 1.5% improvement over RF baseline
# approximately >= €95K relative to ~€6.34M
MIN_IMPROVEMENT = 0.015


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

    # Context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# ============================================================
# HELPERS
# ============================================================

def fit_imputer(X_train):
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    return imputer, X_train_imp


def transform_imputer(imputer, X):
    return imputer.transform(X)


def rf_regressor():
    return RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def rf_classifier():
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def log_ratio_to_value(current_value, predicted_log_change):
    """
    Convert predicted log change back to euro market value.
    """
    return current_value * np.exp(predicted_log_change)


def empirical_quantile(values, q):
    """
    Robust empirical quantile.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    q = float(np.clip(q, 0.0, 1.0))

    return float(np.quantile(values, q))


def mixture_median(p, nonbreakout_values, breakout_values):
    """
    Conditional median of:

        (1-p) * F0 + p * F1

    where:

        F0 = non-breakout log-change distribution
        F1 = breakout log-change distribution

    Closed-form mixture median approximation:

        if p < 0.5:
            F0^-1(0.5 / (1-p))

        if p >= 0.5:
            F1^-1((p-0.5) / p)
    """

    p = float(np.clip(p, 0.0, 1.0))

    if p < 0.5:

        q = 0.5 / (1.0 - p)

        return empirical_quantile(
            nonbreakout_values,
            q
        )

    else:

        q = (p - 0.5) / p

        return empirical_quantile(
            breakout_values,
            q
        )


def mixture_mean(
    p,
    nonbreakout_pred,
    breakout_values
):
    """
    Mixture mean.

    Non-breakout component:
        RF prediction

    Breakout component:
        empirical mean breakout log-change
    """

    p = float(np.clip(p, 0.0, 1.0))

    breakout_mean = np.mean(
        breakout_values
    )

    return (
        (1.0 - p) * nonbreakout_pred
        + p * breakout_mean
    )


def print_metrics(
    name,
    y_true_value,
    y_pred_value
):

    mae = mean_absolute_error(
        y_true_value,
        y_pred_value
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true_value,
            y_pred_value
        )
    )

    print(
        f"{name:<30}"
        f"MAE = €{mae:,.0f}    "
        f"RMSE = €{rmse:,.0f}"
    )

    return mae, rmse


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 80)
print("BREAKOUT MIXTURE MODEL")
print("=" * 80)

print("\nLoading dataset:")

df = pd.read_csv(DATA_FILE)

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
        "Missing required columns:\n"
        + "\n".join(missing)
    )


df = df.copy()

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
# BREAKOUT LABEL
# ============================================================

df["value_ratio"] = (
    df["next_market_value_eur"]
    / df["current_market_value_eur"]
)

df["breakout"] = (
    df["value_ratio"] >= BREAKOUT_THRESHOLD
).astype(int)


print("\nBreakout definition:")
print(
    f"next_value / current_value >= "
    f"{BREAKOUT_THRESHOLD:.1f}x"
)

print(
    f"Overall breakout rate: "
    f"{df['breakout'].mean():.2%}"
)


# ============================================================
# SANITY CHECK
# ============================================================

print("\nSeason counts:")

print(
    df.groupby("season")
      .size()
      .to_string()
)


# ============================================================
# STORAGE
# ============================================================

all_results = []
fold_results = []


# ============================================================
# ROLLING VALIDATION
# ============================================================

for validation_year in FOLDS:

    print("\n")
    print("=" * 80)
    print(f"VALIDATION YEAR: {validation_year}")
    print("=" * 80)

    train = df[
        df["season"] < validation_year
    ].copy()

    valid = df[
        df["season"] == validation_year
    ].copy()

    print(
        f"Train rows: {len(train)}"
    )

    print(
        f"Validation rows: {len(valid)}"
    )

    print(
        f"Train seasons: "
        f"{sorted(train['season'].unique())}"
    )

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    X_train = train[FEATURES]
    X_valid = valid[FEATURES]

    y_train = train["log_value_change"].to_numpy()
    y_valid = valid["log_value_change"].to_numpy()

    current_valid = (
        valid["current_market_value_eur"]
        .to_numpy()
    )

    actual_valid = (
        valid["next_market_value_eur"]
        .to_numpy()
    )

    # --------------------------------------------------------
    # IMPUTATION
    # --------------------------------------------------------

    imputer, X_train_imp = fit_imputer(
        X_train
    )

    X_valid_imp = transform_imputer(
        imputer,
        X_valid
    )

    # ========================================================
    # BASE RF SANITY CHECK
    # ========================================================

    print("\nTraining normal RF...")

    base_rf = rf_regressor()

    base_rf.fit(
        X_train_imp,
        y_train
    )

    rf_log_pred = base_rf.predict(
        X_valid_imp
    )

    rf_value_pred = log_ratio_to_value(
        current_valid,
        rf_log_pred
    )

    # ========================================================
    # NAIVE BASELINE
    # ========================================================

    naive_pred = current_valid.copy()

    # ========================================================
    # BREAKOUT CLASSIFIER
    # ========================================================

    print(
        "\nTraining breakout classifier..."
    )

    y_break_train = train[
        "breakout"
    ].to_numpy()

    y_break_valid = valid[
        "breakout"
    ].to_numpy()

    classifier = rf_classifier()

    classifier.fit(
        X_train_imp,
        y_break_train
    )

    raw_prob = classifier.predict_proba(
        X_valid_imp
    )[:, 1]

    # --------------------------------------------------------
    # CALIBRATION
    #
    # Calibration is performed using ONLY training data.
    # We create out-of-fold predictions on the training set.
    # --------------------------------------------------------

    print(
        "Calibrating breakout probabilities..."
    )

    train_breakout_prob = np.zeros(
        len(train),
        dtype=float
    )

    # Need enough examples in each class.
    class_counts = (
        train["breakout"]
        .value_counts()
    )

    if (
        len(class_counts) == 2
        and class_counts.min() >= 3
    ):

        n_splits = min(
            5,
            int(class_counts.min())
        )

        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        X_train_arr = X_train_imp
        y_train_arr = y_break_train

        for inner_train_idx, inner_valid_idx in skf.split(
            X_train_arr,
            y_train_arr
        ):

            inner_model = rf_classifier()

            inner_model.fit(
                X_train_arr[inner_train_idx],
                y_train_arr[inner_train_idx]
            )

            train_breakout_prob[
                inner_valid_idx
            ] = inner_model.predict_proba(
                X_train_arr[inner_valid_idx]
            )[:, 1]

        # Platt-style logistic calibration.
        from sklearn.linear_model import LogisticRegression

        calibrator = LogisticRegression(
            random_state=RANDOM_STATE
        )

        calibrator.fit(
            train_breakout_prob.reshape(-1, 1),
            y_break_train
        )

        calibrated_prob = calibrator.predict_proba(
            raw_prob.reshape(-1, 1)
        )[:, 1]

    else:

        print(
            "WARNING: insufficient class balance "
            "for calibration; using raw probabilities."
        )

        calibrated_prob = raw_prob

    # ========================================================
    # STAGE 2: NON-BREAKOUT MODEL
    # ========================================================

    nonbreakout_mask = (
        y_break_train == 0
    )

    X_nb = X_train_imp[
        nonbreakout_mask
    ]

    y_nb = y_train[
        nonbreakout_mask
    ]

    print(
        "\nNon-breakout training rows:",
        len(y_nb)
    )

    nb_rf = rf_regressor()

    nb_rf.fit(
        X_nb,
        y_nb
    )

    nb_log_pred = nb_rf.predict(
        X_valid_imp
    )

    # ========================================================
    # STAGE 3: BREAKOUT DISTRIBUTION
    # ========================================================

    breakout_train_log = y_train[
        y_break_train == 1
    ]

    nonbreakout_train_log = y_train[
        y_break_train == 0
    ]

    print(
        "Breakout training rows:",
        len(breakout_train_log)
    )

    print(
        "Breakout training median:",
        np.median(
            breakout_train_log
        )
    )

    # ========================================================
    # MIXTURE PREDICTIONS
    # ========================================================

    mixture_median_log = np.zeros(
        len(valid),
        dtype=float
    )

    mixture_mean_log = np.zeros(
        len(valid),
        dtype=float
    )

    nb_median_log = np.zeros(
        len(valid),
        dtype=float
    )

    for i in range(len(valid)):

        p = calibrated_prob[i]

        # Mixture median
        mixture_median_log[i] = (
            mixture_median(
                p,
                nonbreakout_train_log,
                breakout_train_log
            )
        )

        # Non-breakout-only median
        nb_median_log[i] = (
            empirical_quantile(
                nonbreakout_train_log,
                0.5
            )
        )

        # Mixture mean
        mixture_mean_log[i] = (
            mixture_mean(
                p,
                nb_log_pred[i],
                breakout_train_log
            )
        )

    # ========================================================
    # PERFECT BREAKOUT CEILING
    # ========================================================

    perfect_breakout_log = (
        nb_log_pred.copy()
    )

    breakout_actual_mask = (
        y_break_valid == 1
    )

    # For actual breakouts, give the model the actual
    # breakout log change. This is a diagnostic ceiling,
    # NOT a deployable model.
    perfect_breakout_log[
        breakout_actual_mask
    ] = y_valid[
        breakout_actual_mask
    ]

    # ========================================================
    # CONVERT TO EURO VALUES
    # ========================================================

    nb_median_value = (
        log_ratio_to_value(
            current_valid,
            nb_median_log
        )
    )

    mixture_median_value = (
        log_ratio_to_value(
            current_valid,
            mixture_median_log
        )
    )

    mixture_mean_value = (
        log_ratio_to_value(
            current_valid,
            mixture_mean_log
        )
    )

    perfect_breakout_value = (
        log_ratio_to_value(
            current_valid,
            perfect_breakout_log
        )
    )

    # ========================================================
    # METRICS
    # ========================================================

    print("\nRESULTS")

    metrics = {}

    metrics["naive_mae"], metrics["naive_rmse"] = (
        print_metrics(
            "Naive current value",
            actual_valid,
            naive_pred
        )
    )

    metrics["rf_mae"], metrics["rf_rmse"] = (
        print_metrics(
            "Normal RF",
            actual_valid,
            rf_value_pred
        )
    )

    metrics["nb_median_mae"], metrics["nb_median_rmse"] = (
        print_metrics(
            "Non-breakout median",
            actual_valid,
            nb_median_value
        )
    )

    metrics["mixture_median_mae"], metrics["mixture_median_rmse"] = (
        print_metrics(
            "Mixture median",
            actual_valid,
            mixture_median_value
        )
    )

    metrics["mixture_mean_mae"], metrics["mixture_mean_rmse"] = (
        print_metrics(
            "Mixture mean",
            actual_valid,
            mixture_mean_value
        )
    )

    metrics["perfect_breakout_mae"], metrics["perfect_breakout_rmse"] = (
        print_metrics(
            "Perfect breakout ceiling",
            actual_valid,
            perfect_breakout_value
        )
    )

    # ========================================================
    # BREAKOUT METRICS
    # ========================================================

    if len(np.unique(y_break_valid)) == 2:

        roc = roc_auc_score(
            y_break_valid,
            calibrated_prob
        )

        pr = average_precision_score(
            y_break_valid,
            calibrated_prob
        )

        brier = brier_score_loss(
            y_break_valid,
            calibrated_prob
        )

    else:

        roc = np.nan
        pr = np.nan
        brier = np.nan

    print(
        f"\nBreakout ROC-AUC: {roc:.4f}"
    )

    print(
        f"Breakout PR-AUC:  {pr:.4f}"
    )

    print(
        f"Breakout Brier:   {brier:.4f}"
    )

    # ========================================================
    # BREAKOUT ERROR ANALYSIS
    # ========================================================

    actual_breakout = (
        y_break_valid == 1
    )

    actual_nonbreakout = (
        y_break_valid == 0
    )

    if actual_breakout.any():

        breakout_mae = mean_absolute_error(
            actual_valid[actual_breakout],
            mixture_median_value[actual_breakout]
        )

        rf_breakout_mae = mean_absolute_error(
            actual_valid[actual_breakout],
            rf_value_pred[actual_breakout]
        )

    else:

        breakout_mae = np.nan
        rf_breakout_mae = np.nan

    if actual_nonbreakout.any():

        nonbreakout_mae = mean_absolute_error(
            actual_valid[actual_nonbreakout],
            mixture_median_value[actual_nonbreakout]
        )

        rf_nonbreakout_mae = mean_absolute_error(
            actual_valid[actual_nonbreakout],
            rf_value_pred[actual_nonbreakout]
        )

    else:

        nonbreakout_mae = np.nan
        rf_nonbreakout_mae = np.nan

    print(
        f"\nBreakout rows: {actual_breakout.sum()}"
    )

    print(
        f"Non-breakout rows: "
        f"{actual_nonbreakout.sum()}"
    )

    print(
        f"Mixture breakout MAE: "
        f"€{breakout_mae:,.0f}"
    )

    print(
        f"RF breakout MAE: "
        f"€{rf_breakout_mae:,.0f}"
    )

    print(
        f"Mixture non-breakout MAE: "
        f"€{nonbreakout_mae:,.0f}"
    )

    print(
        f"RF non-breakout MAE: "
        f"€{rf_nonbreakout_mae:,.0f}"
    )

    # ========================================================
    # TOP BREAKOUT RANKING
    # ========================================================

    ranking = pd.DataFrame({
        "player": valid["player_name"].values,
        "actual_breakout": y_break_valid,
        "prob": calibrated_prob,
        "actual_value": actual_valid,
        "mixture_pred": mixture_median_value,
        "rf_pred": rf_value_pred,
    })

    ranking = ranking.sort_values(
        "prob",
        ascending=False
    )

    top10 = ranking.head(10)
    top20 = ranking.head(20)
    top50 = ranking.head(50)

    top10_hits = top10["actual_breakout"].sum()
    top20_hits = top20["actual_breakout"].sum()
    top50_hits = top50["actual_breakout"].sum()

    print(
        f"\nBreakouts captured:"
    )

    print(
        f"Top 10: "
        f"{top10_hits}/{actual_breakout.sum()}"
    )

    print(
        f"Top 20: "
        f"{top20_hits}/{actual_breakout.sum()}"
    )

    print(
        f"Top 50: "
        f"{top50_hits}/{actual_breakout.sum()}"
    )

    # ========================================================
    # STORE RESULTS
    # ========================================================

    fold_results.append({
        "season": validation_year,

        "naive_mae": metrics["naive_mae"],
        "rf_mae": metrics["rf_mae"],
        "nb_median_mae": metrics["nb_median_mae"],
        "mixture_median_mae": metrics["mixture_median_mae"],
        "mixture_mean_mae": metrics["mixture_mean_mae"],
        "perfect_breakout_mae": metrics["perfect_breakout_mae"],

        "naive_rmse": metrics["naive_rmse"],
        "rf_rmse": metrics["rf_rmse"],
        "mixture_median_rmse": metrics["mixture_median_rmse"],
        "mixture_mean_rmse": metrics["mixture_mean_rmse"],

        "breakout_roc_auc": roc,
        "breakout_pr_auc": pr,
        "breakout_brier": brier,

        "breakout_mae": breakout_mae,
        "rf_breakout_mae": rf_breakout_mae,

        "nonbreakout_mae": nonbreakout_mae,
        "rf_nonbreakout_mae": rf_nonbreakout_mae,

        "n_validation": len(valid),
        "n_breakouts": int(actual_breakout.sum()),

        "top10_hits": int(top10_hits),
        "top20_hits": int(top20_hits),
        "top50_hits": int(top50_hits),
    })

    # Detailed predictions
    fold_output = valid[
        [
            "season",
            "player_name",
            "current_market_value_eur",
            "next_market_value_eur",
            "value_ratio",
            "breakout",
        ]
    ].copy()

    fold_output["breakout_probability"] = calibrated_prob
    fold_output["rf_predicted_value"] = rf_value_pred
    fold_output["mixture_median_value"] = mixture_median_value
    fold_output["mixture_mean_value"] = mixture_mean_value

    fold_output["rf_error"] = (
        np.abs(
            fold_output["next_market_value_eur"]
            - fold_output["rf_predicted_value"]
        )
    )

    fold_output["mixture_error"] = (
        np.abs(
            fold_output["next_market_value_eur"]
            - fold_output["mixture_median_value"]
        )
    )

    all_results.append(
        fold_output
    )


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

summary_cols = [
    "season",
    "naive_mae",
    "rf_mae",
    "nb_median_mae",
    "mixture_median_mae",
    "mixture_mean_mae",
    "perfect_breakout_mae",
]

print(
    results[summary_cols]
    .to_string(index=False)
)


# ============================================================
# MEAN MAE
# ============================================================

mean_naive = results[
    "naive_mae"
].mean()

mean_rf = results[
    "rf_mae"
].mean()

mean_nb = results[
    "nb_median_mae"
].mean()

mean_mix_median = results[
    "mixture_median_mae"
].mean()

mean_mix_mean = results[
    "mixture_mean_mae"
].mean()

mean_ceiling = results[
    "perfect_breakout_mae"
].mean()


print("\n")
print("=" * 80)
print("MEAN MAE")
print("=" * 80)

print(
    f"Naive:             €{mean_naive:,.0f}"
)

print(
    f"Normal RF:         €{mean_rf:,.0f}"
)

print(
    f"Non-breakout:      €{mean_nb:,.0f}"
)

print(
    f"Mixture median:    €{mean_mix_median:,.0f}"
)

print(
    f"Mixture mean:      €{mean_mix_mean:,.0f}"
)

print(
    f"Perfect breakout:  €{mean_ceiling:,.0f}"
)


# ============================================================
# IMPROVEMENTS
# ============================================================

rf_to_mix = (
    (mean_rf - mean_mix_median)
    / mean_rf
)

rf_to_mix_mean = (
    (mean_rf - mean_mix_mean)
    / mean_rf
)

print("\n")
print("=" * 80)
print("IMPROVEMENT VS NORMAL RF")
print("=" * 80)

print(
    f"Mixture median: "
    f"{rf_to_mix:.2%}"
)

print(
    f"Mixture mean:   "
    f"{rf_to_mix_mean:.2%}"
)


# ============================================================
# FOLD-BY-FOLD IMPROVEMENT
# ============================================================

results["mixture_improvement"] = (
    (
        results["rf_mae"]
        - results["mixture_median_mae"]
    )
    / results["rf_mae"]
)

print("\nFold improvements:")

print(
    results[
        [
            "season",
            "rf_mae",
            "mixture_median_mae",
            "mixture_improvement",
        ]
    ].to_string(index=False)
)


# ============================================================
# PRE-REGISTERED CHECK
# ============================================================

print("\n")
print("=" * 80)
print("PRE-REGISTERED SUCCESS CHECK")
print("=" * 80)

required_improvement = (
    mean_rf * MIN_IMPROVEMENT
)

print(
    f"Required MAE reduction: "
    f"€{required_improvement:,.0f}"
)

print(
    f"Actual MAE reduction: "
    f"€{mean_rf - mean_mix_median:,.0f}"
)

condition_1 = (
    rf_to_mix >= MIN_IMPROVEMENT
)

condition_2 = (
    (results["mixture_improvement"] >= 0).sum()
    >= 2
)

condition_3 = (
    results["mixture_improvement"].min()
    >= -0.005
)

if condition_1:
    print("✓ >= 1.5% overall improvement")
else:
    print("✗ < 1.5% overall improvement")

if condition_2:
    print("✓ Improves in at least 2/3 folds")
else:
    print("✗ Does not improve in at least 2/3 folds")

if condition_3:
    print("✓ No fold is worse by >0.5%")
else:
    print("✗ At least one fold is worse by >0.5%")


if (
    condition_1
    and condition_2
    and condition_3
):

    print(
        "\n>>> MIXTURE MODEL PASSES THE "
        "PRE-REGISTERED TEST <<<"
    )

else:

    print(
        "\n>>> MIXTURE MODEL DOES NOT PASS "
        "THE PRE-REGISTERED TEST <<<"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

output_predictions = pd.concat(
    all_results,
    ignore_index=True
)

output_file = (
    ROOT
    / "data"
    / "processed"
    / "breakout_mixture_predictions.csv"
)

summary_file = (
    ROOT
    / "data"
    / "processed"
    / "breakout_mixture_summary.csv"
)

output_predictions.to_csv(
    output_file,
    index=False
)

results.to_csv(
    summary_file,
    index=False
)

print("\nSaved:")
print(output_file)
print(summary_file)

print("\nDONE.")