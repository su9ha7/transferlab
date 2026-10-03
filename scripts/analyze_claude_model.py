import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "claude_style_features.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("CLAUDE MODEL ERROR ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)


# ============================================================
# SPLIT
# ============================================================

train_df = df[df["season"].isin([2020, 2021, 2022])].copy()
val_df = df[df["season"] == 2023].copy()
test_df = df[df["season"] == 2024].copy()

train_val_df = pd.concat(
    [train_df, val_df],
    ignore_index=True
)


# ============================================================
# FEATURES
# ============================================================

exclude_cols = [
    "player_name",
    "player",
    "season",
    "position",
    "next_market_value_eur",
    "log_value_change",
]

feature_cols = [
    c for c in df.columns
    if c not in exclude_cols
]


X_train_val = train_val_df[feature_cols]
y_train_val = train_val_df["log_value_change"]

X_test = test_df[feature_cols]


# ============================================================
# IMPUTATION
# ============================================================

imputer = SimpleImputer(strategy="median")

X_train_val_imp = imputer.fit_transform(X_train_val)
X_test_imp = imputer.transform(X_test)


# ============================================================
# TRAIN FINAL MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=500,
    max_features=0.5,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1,
)

model.fit(
    X_train_val_imp,
    y_train_val
)


# ============================================================
# PREDICT
# ============================================================

predicted_log_change = model.predict(X_test_imp)

current_value = test_df["current_market_value_eur"].values
actual_value = test_df["next_market_value_eur"].values

predicted_value = (
    current_value
    * np.exp(predicted_log_change)
)


# ============================================================
# CREATE ANALYSIS DATAFRAME
# ============================================================

results = test_df[
    [
        "season",
        "position",
        "current_market_value_eur",
        "next_market_value_eur",
    ]
].copy()

results["predicted_market_value"] = predicted_value

results["absolute_error"] = (
    abs(
        results["next_market_value_eur"]
        - results["predicted_market_value"]
    )
)

results["baseline_absolute_error"] = (
    abs(
        results["next_market_value_eur"]
        - results["current_market_value_eur"]
    )
)


# ============================================================
# OVERALL
# ============================================================

print("\n" + "=" * 70)
print("OVERALL TEST ERROR")
print("=" * 70)

print(
    f"Model MAE:    "
    f"€{results['absolute_error'].mean():,.0f}"
)

print(
    f"Baseline MAE: "
    f"€{results['baseline_absolute_error'].mean():,.0f}"
)


# ============================================================
# BY POSITION
# ============================================================

print("\n" + "=" * 70)
print("MAE BY POSITION")
print("=" * 70)

position_results = (
    results
    .groupby("position")
    .agg(
        players=("absolute_error", "count"),
        model_mae=("absolute_error", "mean"),
        baseline_mae=("baseline_absolute_error", "mean"),
        actual_avg_value=(
            "next_market_value_eur",
            "mean"
        ),
        predicted_avg_value=(
            "predicted_market_value",
            "mean"
        ),
    )
)

position_results["improvement_pct"] = (
    (
        position_results["baseline_mae"]
        - position_results["model_mae"]
    )
    / position_results["baseline_mae"]
    * 100
)

print(
    position_results
    .sort_values("model_mae")
    .to_string()
)


# ============================================================
# VALUE BANDS
# ============================================================

# IMPORTANT:
# Band thresholds are calculated ONLY from train+validation
# current market values, not from the test set.

train_value_quantiles = (
    train_val_df["current_market_value_eur"]
    .quantile([0.25, 0.50, 0.75])
)

q25 = train_value_quantiles.iloc[0]
q50 = train_value_quantiles.iloc[1]
q75 = train_value_quantiles.iloc[2]


def value_band(value):

    if value <= q25:
        return "Low"

    elif value <= q50:
        return "Lower-Mid"

    elif value <= q75:
        return "Upper-Mid"

    else:
        return "High"


results["value_band"] = (
    results["current_market_value_eur"]
    .apply(value_band)
)


# ============================================================
# MAE BY VALUE BAND
# ============================================================

print("\n" + "=" * 70)
print("MAE BY CURRENT MARKET-VALUE BAND")
print("=" * 70)

print(
    f"\nBand thresholds from train+validation:"
    f"\nLow:       <= €{q25:,.0f}"
    f"\nLower-Mid: <= €{q50:,.0f}"
    f"\nUpper-Mid: <= €{q75:,.0f}"
    f"\nHigh:       > €{q75:,.0f}"
)

value_results = (
    results
    .groupby("value_band", observed=True)
    .agg(
        players=("absolute_error", "count"),
        model_mae=("absolute_error", "mean"),
        baseline_mae=("baseline_absolute_error", "mean"),
        actual_avg_value=(
            "next_market_value_eur",
            "mean"
        ),
        predicted_avg_value=(
            "predicted_market_value",
            "mean"
        ),
    )
)

value_results["improvement_pct"] = (
    (
        value_results["baseline_mae"]
        - value_results["model_mae"]
    )
    / value_results["baseline_mae"]
    * 100
)

band_order = [
    "Low",
    "Lower-Mid",
    "Upper-Mid",
    "High",
]

value_results = value_results.reindex(band_order)

print(
    value_results.to_string()
)


# ============================================================
# BIGGEST ERRORS
# ============================================================

print("\n" + "=" * 70)
print("10 LARGEST ABSOLUTE ERRORS")
print("=" * 70)

largest_errors = results.sort_values(
    "absolute_error",
    ascending=False
).head(10)

display_cols = [
    "position",
    "value_band",
    "current_market_value_eur",
    "next_market_value_eur",
    "predicted_market_value",
    "absolute_error",
]

print(
    largest_errors[display_cols]
    .to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

output_file = (
    BASE_DIR
    / "data"
    / "processed"
    / "claude_model_test_predictions.csv"
)

results.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 70)
print("SAVED")
print("=" * 70)

print(output_file)