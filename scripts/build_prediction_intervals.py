import os
import numpy as np
import pandas as pd
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

ROOT = f"{_REPO_ROOT}"

INPUT_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "locked_rf_predictions_2021_2023.csv"
)

OUTPUT_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "prediction_interval_results.csv"
)

PREDICTIONS_OUTPUT_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "predictions_with_intervals.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 75)
print("EMPIRICAL PREDICTION INTERVAL ANALYSIS")
print("=" * 75)

print("\nLoading:")
print(INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

print(f"\nRows: {len(df)}")
print(f"Columns: {len(df.columns)}")


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required = [
    "season",
    "current_market_value_eur",
    "actual_next_market_value_eur",
    "predicted_next_market_value_eur",
    "prediction_error_eur",
    "absolute_error_eur"
]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing)
    )


# ============================================================
# CLEAN
# ============================================================

df = df.copy()

df = df[
    np.isfinite(
        df["actual_next_market_value_eur"]
    )
    &
    np.isfinite(
        df["predicted_next_market_value_eur"]
    )
    &
    np.isfinite(
        df["prediction_error_eur"]
    )
].copy()

print(
    f"\nValid prediction rows: {len(df)}"
)


# ============================================================
# BASIC ERROR STATISTICS
# ============================================================

errors = df[
    "prediction_error_eur"
].values

absolute_errors = np.abs(errors)

print("\n")
print("=" * 75)
print("ERROR DISTRIBUTION")
print("=" * 75)

print(
    f"\nMean error: "
    f"€{np.mean(errors):,.0f}"
)

print(
    f"Median error: "
    f"€{np.median(errors):,.0f}"
)

print(
    f"MAE: "
    f"€{np.mean(absolute_errors):,.0f}"
)

print(
    f"RMSE: "
    f"€{np.sqrt(np.mean(errors ** 2)):,.0f}"
)


# ============================================================
# EMPIRICAL GLOBAL INTERVALS
# ============================================================

# For a central prediction interval:
#
# 80% interval:
#   lower error quantile = 10th percentile
#   upper error quantile = 90th percentile
#
# 90% interval:
#   lower = 5th percentile
#   upper = 95th percentile

q10 = np.percentile(
    errors,
    10
)

q90 = np.percentile(
    errors,
    90
)

q05 = np.percentile(
    errors,
    5
)

q95 = np.percentile(
    errors,
    95
)

print("\n")
print("=" * 75)
print("GLOBAL EMPIRICAL INTERVALS")
print("=" * 75)

print(
    f"\n80% error interval:"
)

print(
    f"  Lower error: "
    f"€{q10:,.0f}"
)

print(
    f"  Upper error: "
    f"€{q90:,.0f}"
)

print(
    f"\n90% error interval:"
)

print(
    f"  Lower error: "
    f"€{q05:,.0f}"
)

print(
    f"  Upper error: "
    f"€{q95:,.0f}"
)


# ============================================================
# COVERAGE TEST
# ============================================================

predicted = df[
    "predicted_next_market_value_eur"
].values

actual = df[
    "actual_next_market_value_eur"
].values

# Important:
# prediction + error = actual
#
# Therefore:
# lower = prediction + lower error quantile
# upper = prediction + upper error quantile

lower_80 = np.maximum(
    0,
    predicted + q10
)

upper_80 = np.maximum(
    0,
    predicted + q90
)

lower_90 = np.maximum(
    0,
    predicted + q05
)

upper_90 = np.maximum(
    0,
    predicted + q95
)

inside_80 = (
    (actual >= lower_80)
    &
    (actual <= upper_80)
)

inside_90 = (
    (actual >= lower_90)
    &
    (actual <= upper_90)
)

coverage_80 = (
    inside_80.mean() * 100
)

coverage_90 = (
    inside_90.mean() * 100
)

print("\n")
print("=" * 75)
print("GLOBAL COVERAGE")
print("=" * 75)

print(
    f"\nClaimed 80% interval:"
)

print(
    f"  Actual coverage: "
    f"{coverage_80:.2f}%"
)

print(
    f"\nClaimed 90% interval:"
)

print(
    f"  Actual coverage: "
    f"{coverage_90:.2f}%"
)


# ============================================================
# VALUE-SCALED ERROR
# ============================================================

# A €6M error means something completely different for:
#
# €2M player
# €100M player
#
# So calculate error relative to current market value.

current_value = df[
    "current_market_value_eur"
].values

# Avoid division by zero
safe_current_value = np.maximum(
    current_value,
    1
)

relative_error = (
    errors
    / safe_current_value
)

relative_abs_error = np.abs(
    relative_error
)

df["relative_error"] = relative_error

print("\n")
print("=" * 75)
print("RELATIVE ERROR")
print("=" * 75)

print(
    f"\nMedian absolute relative error: "
    f"{np.median(relative_abs_error) * 100:.2f}%"
)

print(
    f"Mean absolute relative error: "
    f"{np.mean(relative_abs_error) * 100:.2f}%"
)

print(
    f"90th percentile absolute relative error: "
    f"{np.percentile(relative_abs_error, 90) * 100:.2f}%"
)


# ============================================================
# RELATIVE INTERVAL
# ============================================================

relative_q10 = np.percentile(
    relative_error,
    10
)

relative_q90 = np.percentile(
    relative_error,
    90
)

relative_q05 = np.percentile(
    relative_error,
    5
)

relative_q95 = np.percentile(
    relative_error,
    95
)

print("\n")
print("=" * 75)
print("RELATIVE ERROR INTERVALS")
print("=" * 75)

print(
    f"\n80% relative error interval:"
)

print(
    f"  Lower: "
    f"{relative_q10 * 100:.2f}%"
)

print(
    f"  Upper: "
    f"{relative_q90 * 100:.2f}%"
)

print(
    f"\n90% relative error interval:"
)

print(
    f"  Lower: "
    f"{relative_q05 * 100:.2f}%"
)

print(
    f"  Upper: "
    f"{relative_q95 * 100:.2f}%"
)


# ============================================================
# VALUE-SCALED COVERAGE
# ============================================================

relative_lower_80 = (
    predicted
    * (1 + relative_q10)
)

relative_upper_80 = (
    predicted
    * (1 + relative_q90)
)

relative_lower_90 = (
    predicted
    * (1 + relative_q05)
)

relative_upper_90 = (
    predicted
    * (1 + relative_q95)
)

relative_lower_80 = np.maximum(
    0,
    relative_lower_80
)

relative_lower_90 = np.maximum(
    0,
    relative_lower_90
)

inside_relative_80 = (
    (actual >= relative_lower_80)
    &
    (actual <= relative_upper_80)
)

inside_relative_90 = (
    (actual >= relative_lower_90)
    &
    (actual <= relative_upper_90)
)

relative_coverage_80 = (
    inside_relative_80.mean() * 100
)

relative_coverage_90 = (
    inside_relative_90.mean() * 100
)

print("\n")
print("=" * 75)
print("VALUE-SCALED COVERAGE")
print("=" * 75)

print(
    f"\n80% relative interval coverage: "
    f"{relative_coverage_80:.2f}%"
)

print(
    f"90% relative interval coverage: "
    f"{relative_coverage_90:.2f}%"
)


# ============================================================
# ERROR BY CURRENT MARKET VALUE
# ============================================================

def value_bucket(value):

    if value < 1_000_000:
        return "<€1M"

    elif value < 5_000_000:
        return "€1–5M"

    elif value < 10_000_000:
        return "€5–10M"

    elif value < 25_000_000:
        return "€10–25M"

    elif value < 50_000_000:
        return "€25–50M"

    else:
        return "€50M+"


df["value_bucket"] = (
    df["current_market_value_eur"]
    .apply(value_bucket)
)

bucket_order = [
    "<€1M",
    "€1–5M",
    "€5–10M",
    "€10–25M",
    "€25–50M",
    "€50M+"
]

print("\n")
print("=" * 75)
print("UNCERTAINTY BY CURRENT MARKET VALUE")
print("=" * 75)

bucket_results = []

for bucket in bucket_order:

    subset = df[
        df["value_bucket"] == bucket
    ]

    if len(subset) == 0:
        continue

    bucket_errors = subset[
        "prediction_error_eur"
    ].values

    bucket_abs = np.abs(
        bucket_errors
    )

    lower = np.percentile(
        bucket_errors,
        10
    )

    upper = np.percentile(
        bucket_errors,
        90
    )

    print(
        f"\n{bucket}"
    )

    print(
        f"  n: {len(subset)}"
    )

    print(
        f"  MAE: "
        f"€{np.mean(bucket_abs):,.0f}"
    )

    print(
        f"  80% error interval: "
        f"€{lower:,.0f} "
        f"to "
        f"€{upper:,.0f}"
    )

    bucket_results.append({
        "value_bucket": bucket,
        "n": len(subset),
        "mae": np.mean(bucket_abs),
        "lower_error_80": lower,
        "upper_error_80": upper
    })


bucket_results_df = pd.DataFrame(
    bucket_results
)


# ============================================================
# ERROR BY AGE
# ============================================================

if "age" in df.columns:

    def age_bucket(age):

        if age < 20:
            return "<20"

        elif age < 23:
            return "20–23"

        elif age < 26:
            return "23–26"

        elif age < 30:
            return "26–30"

        else:
            return "30+"

    df["age_bucket"] = (
        df["age"].apply(age_bucket)
    )

    age_order = [
        "<20",
        "20–23",
        "23–26",
        "26–30",
        "30+"
    ]

    print("\n")
    print("=" * 75)
    print("UNCERTAINTY BY AGE")
    print("=" * 75)

    for bucket in age_order:

        subset = df[
            df["age_bucket"] == bucket
        ]

        if len(subset) == 0:
            continue

        bucket_errors = subset[
            "prediction_error_eur"
        ].values

        lower = np.percentile(
            bucket_errors,
            10
        )

        upper = np.percentile(
            bucket_errors,
            90
        )

        mae = np.mean(
            np.abs(bucket_errors)
        )

        print(
            f"\n{bucket}"
        )

        print(
            f"  n: {len(subset)}"
        )

        print(
            f"  MAE: "
            f"€{mae:,.0f}"
        )

        print(
            f"  80% error interval: "
            f"€{lower:,.0f} "
            f"to "
            f"€{upper:,.0f}"
        )


# ============================================================
# ADD GLOBAL INTERVALS TO EVERY PREDICTION
# ============================================================

df["global_80_lower"] = lower_80
df["global_80_upper"] = upper_80

df["global_90_lower"] = lower_90
df["global_90_upper"] = upper_90

df["relative_80_lower"] = (
    relative_lower_80
)

df["relative_80_upper"] = (
    relative_upper_80
)

df["relative_90_lower"] = (
    relative_lower_90
)

df["relative_90_upper"] = (
    relative_upper_90
)


# ============================================================
# SAVE PREDICTIONS WITH INTERVALS
# ============================================================

df.to_csv(
    PREDICTIONS_OUTPUT_PATH,
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_rows = [

    {
        "interval_type": "absolute",
        "coverage_level": 0.80,
        "lower_error": q10,
        "upper_error": q90,
        "observed_coverage_pct": coverage_80
    },

    {
        "interval_type": "absolute",
        "coverage_level": 0.90,
        "lower_error": q05,
        "upper_error": q95,
        "observed_coverage_pct": coverage_90
    },

    {
        "interval_type": "relative",
        "coverage_level": 0.80,
        "lower_error": relative_q10,
        "upper_error": relative_q90,
        "observed_coverage_pct":
            relative_coverage_80
    },

    {
        "interval_type": "relative",
        "coverage_level": 0.90,
        "lower_error": relative_q05,
        "upper_error": relative_q95,
        "observed_coverage_pct":
            relative_coverage_90
    }
]

summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# EXAMPLE FORECASTS
# ============================================================

print("\n")
print("=" * 75)
print("EXAMPLE €25M PLAYER")
print("=" * 75)

example_prediction = 32_000_000

example_abs_lower = max(
    0,
    example_prediction + q10
)

example_abs_upper = max(
    0,
    example_prediction + q90
)

example_rel_lower = max(
    0,
    example_prediction
    * (1 + relative_q10)
)

example_rel_upper = max(
    0,
    example_prediction
    * (1 + relative_q90)
)

print(
    f"\nForecast: "
    f"€{example_prediction:,.0f}"
)

print(
    f"\nAbsolute 80% interval:"
)

print(
    f"  €{example_abs_lower:,.0f}"
    f" – "
    f"€{example_abs_upper:,.0f}"
)

print(
    f"\nRelative 80% interval:"
)

print(
    f"  €{example_rel_lower:,.0f}"
    f" – "
    f"€{example_rel_upper:,.0f}"
)


# ============================================================
# DONE
# ============================================================

print("\n")
print("=" * 75)
print("DONE")
print("=" * 75)

print(
    "\nInterval summary saved to:"
)

print(
    OUTPUT_PATH
)

print(
    "\nPredictions with intervals saved to:"
)

print(
    PREDICTIONS_OUTPUT_PATH
)