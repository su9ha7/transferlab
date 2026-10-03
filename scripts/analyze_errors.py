import pandas as pd
import numpy as np
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATH
# ============================================================

BASE = f"{_REPO_ROOT}"

INPUT_PATH = (
    BASE +
    "/data/processed/final_2024_test_predictions.csv"
)


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT_PATH)

print("=" * 70)
print("FINAL TEST ERROR ANALYSIS")
print("=" * 70)

print(f"\nRows: {len(df)}")


# ============================================================
# BASIC ERRORS
# ============================================================

df["error"] = (
    df["predicted_next_market_value_eur"]
    -
    df["next_market_value_eur"]
)

df["absolute_error"] = (
    df["absolute_error_eur"]
)

df["percentage_error"] = (
    df["absolute_error"]
    /
    df["next_market_value_eur"]
    *
    100
)


# ============================================================
# 1. OVERALL
# ============================================================

print("\n")
print("=" * 70)
print("1. OVERALL ERROR")
print("=" * 70)

mae = df["absolute_error"].mean()

median_ae = df["absolute_error"].median()

rmse = np.sqrt(
    np.mean(
        df["error"] ** 2
    )
)

mape = df["percentage_error"].mean()

median_percentage_error = (
    df["percentage_error"].median()
)

print(
    f"MAE:                 €{mae:,.0f}"
)

print(
    f"Median absolute error: €{median_ae:,.0f}"
)

print(
    f"RMSE:                €{rmse:,.0f}"
)

print(
    f"MAPE:                {mape:.2f}%"
)

print(
    f"Median % error:      {median_percentage_error:.2f}%"
)


# ============================================================
# 2. POSITION
# ============================================================

print("\n")
print("=" * 70)
print("2. ERROR BY POSITION")
print("=" * 70)

position_results = (
    df
    .groupby("position")
    .agg(
        players=("player_name", "count"),
        mae=("absolute_error", "mean"),
        median_error=(
            "absolute_error",
            "median"
        ),
        mape=(
            "percentage_error",
            "mean"
        )
    )
    .reset_index()
)

position_results[
    "mae"
] = position_results[
    "mae"
].round(0)

position_results[
    "median_error"
] = position_results[
    "median_error"
].round(0)

position_results[
    "mape"
] = position_results[
    "mape"
].round(2)

print(
    position_results.to_string(
        index=False
    )
)


# ============================================================
# 3. VALUE BANDS
# ============================================================

print("\n")
print("=" * 70)
print("3. ERROR BY CURRENT MARKET VALUE")
print("=" * 70)


def value_band(value):

    if value <= 10_000_000:
        return "≤ €10M"

    elif value <= 20_000_000:
        return "€10M–€20M"

    elif value <= 40_000_000:
        return "€20M–€40M"

    elif value <= 75_000_000:
        return "€40M–€75M"

    else:
        return "> €75M"


df["value_band"] = (
    df[
        "current_market_value_eur"
    ]
    .apply(value_band)
)


band_order = [
    "≤ €10M",
    "€10M–€20M",
    "€20M–€40M",
    "€40M–€75M",
    "> €75M"
]

band_results = (
    df
    .groupby(
        "value_band",
        observed=True
    )
    .agg(
        players=("player_name", "count"),
        mae=("absolute_error", "mean"),
        median_error=(
            "absolute_error",
            "median"
        ),
        mape=(
            "percentage_error",
            "mean"
        )
    )
    .reindex(band_order)
    .reset_index()
)

print(
    band_results.to_string(
        index=False
    )
)


# ============================================================
# 4. VALUE DIRECTION
# ============================================================

print("\n")
print("=" * 70)
print("4. ERROR BY VALUE DIRECTION")
print("=" * 70)


df["value_change"] = (
    df["next_market_value_eur"]
    -
    df["current_market_value_eur"]
)


def direction(change):

    if change > 0:
        return "Increased"

    elif change < 0:
        return "Decreased"

    else:
        return "Unchanged"


df["direction"] = (
    df["value_change"]
    .apply(direction)
)


direction_results = (
    df
    .groupby("direction")
    .agg(
        players=("player_name", "count"),
        mae=("absolute_error", "mean"),
        median_error=(
            "absolute_error",
            "median"
        ),
        mape=(
            "percentage_error",
            "mean"
        )
    )
    .reset_index()
)


print(
    direction_results.to_string(
        index=False
    )
)


# ============================================================
# 5. LARGE VALUE JUMPS
# ============================================================

print("\n")
print("=" * 70)
print("5. LARGE VALUE CHANGES")
print("=" * 70)


df["absolute_value_change"] = (
    df["value_change"]
    .abs()
)


df["relative_value_change"] = (
    df["value_change"]
    /
    df["current_market_value_eur"]
)


large_jump = df[
    df["relative_value_change"].abs()
    >= 0.50
]


print(
    f"\nPlayers with ≥50% value change:"
    f" {len(large_jump)}"
)


if len(large_jump) > 0:

    print(
        f"MAE on these players:"
        f" €{large_jump['absolute_error'].mean():,.0f}"
    )

    print(
        f"MAE on everyone else:"
        f" €{df.loc[~df.index.isin(large_jump.index), 'absolute_error'].mean():,.0f}"
    )


# ============================================================
# 6. ERROR CONTRIBUTION
# ============================================================

print("\n")
print("=" * 70)
print("6. WHERE THE TOTAL ERROR COMES FROM")
print("=" * 70)


total_absolute_error = (
    df["absolute_error"].sum()
)


df["error_contribution_pct"] = (
    df["absolute_error"]
    /
    total_absolute_error
    *
    100
)


top_10 = (
    df
    .sort_values(
        "absolute_error",
        ascending=False
    )
    .head(10)
)


print(
    f"\nTop 10 players contribute:"
    f" {top_10['error_contribution_pct'].sum():.2f}%"
    f" of total absolute error."
)


top_20 = (
    df
    .sort_values(
        "absolute_error",
        ascending=False
    )
    .head(20)
)


print(
    f"Top 20 players contribute:"
    f" {top_20['error_contribution_pct'].sum():.2f}%"
    f" of total absolute error."
)


# ============================================================
# 7. TOP 20 ERRORS
# ============================================================

print("\n")
print("=" * 70)
print("7. TOP 20 ERRORS")
print("=" * 70)


display_cols = [
    "player_name",
    "position",
    "current_market_value_eur",
    "next_market_value_eur",
    "predicted_next_market_value_eur",
    "absolute_error",
    "percentage_error"
]


print(
    top_20[
        display_cols
    ].to_string(
        index=False
    )
)


# ============================================================
# 8. BASELINE COMPARISON
# ============================================================

print("\n")
print("=" * 70)
print("8. MODEL VS CURRENT-VALUE BASELINE")
print("=" * 70)


model_better = (
    df["absolute_error_eur"]
    <
    df["baseline_absolute_error_eur"]
)


baseline_better = (
    df["absolute_error_eur"]
    >
    df["baseline_absolute_error_eur"]
)


same = (
    df["absolute_error_eur"]
    ==
    df["baseline_absolute_error_eur"]
)


print(
    f"\nModel has lower error: "
    f"{model_better.sum()} / {len(df)}"
    f" ({model_better.mean()*100:.2f}%)"
)

print(
    f"Baseline has lower error: "
    f"{baseline_better.sum()} / {len(df)}"
    f" ({baseline_better.mean()*100:.2f}%)"
)

print(
    f"Same error: "
    f"{same.sum()}"
)


print("\n")
print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)