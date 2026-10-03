import pandas as pd
import numpy as np
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(f"{_REPO_ROOT}")

INPUT = BASE_DIR / "data" / "processed" / "claude_style_features_context.csv"
OUTPUT = BASE_DIR / "data" / "processed" / "feature_v2_diagnostics.csv"


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("FEATURE V2 DIAGNOSTICS")
print("=" * 70)

df = pd.read_csv(INPUT)

print(f"\nLoaded: {INPUT}")
print(f"Shape: {df.shape}")

print("\nColumns:")
for c in df.columns:
    print("  ", c)


# ============================================================
# BASIC REQUIRED COLUMNS
# ============================================================

required = [
    "player_name",
    "season",
    "position",
    "current_market_value_eur",
    "minutes_played",
    "appearances",
]

missing = [c for c in required if c not in df.columns]

if missing:
    print("\n❌ Missing required columns:")
    for c in missing:
        print("  ", c)

    print("\nCannot continue safely.")
    raise SystemExit


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    ["player_name", "season"]
).reset_index(drop=True)


# ============================================================
# EXISTING FEATURES CHECK
# ============================================================

print("\n" + "=" * 70)
print("EXISTING FEATURES")
print("=" * 70)

existing_candidates = [
    "mv_change_1y_pct",
    "minutes_change_1y",
    "previous_market_value",
    "previous_mv_change_1y_pct",
    "mv_change_acceleration",
]

for c in existing_candidates:

    if c in df.columns:

        coverage = df[c].notna().mean() * 100

        print(
            f"{c:<35} "
            f"coverage = {coverage:6.2f}%"
        )

    else:

        print(
            f"{c:<35} "
            f"NOT PRESENT"
        )


# ============================================================
# CREATE TEMPORARY FEATURES
# ============================================================

print("\n" + "=" * 70)
print("DERIVING TIER-1 FEATURES")
print("=" * 70)


# ------------------------------------------------------------
# 1. MINUTES GROWTH
# ------------------------------------------------------------

df["previous_minutes"] = (
    df.groupby("player_name")["minutes_played"].shift(1)
)

df["minutes_growth_1y"] = (
    df["minutes_played"]
    - df["previous_minutes"]
)


# ------------------------------------------------------------
# 2. STARTS GROWTH
# ------------------------------------------------------------

if "starts" in df.columns:

    df["previous_starts"] = (
        df.groupby("player_name")["starts"].shift(1)
    )

    df["starts_growth_1y"] = (
        df["starts"]
        - df["previous_starts"]
    )

else:

    df["starts_growth_1y"] = np.nan

    print(
        "⚠️ 'starts' not available"
    )


# ------------------------------------------------------------
# 3. APPEARANCES GROWTH
# ------------------------------------------------------------

df["previous_appearances"] = (
    df.groupby("player_name")["appearances"].shift(1)
)

df["appearances_growth_1y"] = (
    df["appearances"]
    - df["previous_appearances"]
)


# ------------------------------------------------------------
# 4. PERFORMANCE GROWTH
# ------------------------------------------------------------

performance_candidates = [
    "assists_per_90",
    "expected_goals_per_90",
    "expected_assists_per_90",
]

performance_features = [
    c
    for c in performance_candidates
    if c in df.columns
]

if performance_features:

    for c in performance_features:

        previous_col = f"previous_{c}"

        df[previous_col] = (
            df.groupby("player_name")[c].shift(1)
        )

        df[f"{c}_growth_1y"] = (
            df[c]
            - df[previous_col]
        )

else:

    print(
        "⚠️ No common performance features found"
    )


# ------------------------------------------------------------
# 5. MULTI-YEAR MARKET VALUE GROWTH
# ------------------------------------------------------------

df["previous_previous_market_value"] = (
    df.groupby("player_name")
    ["current_market_value_eur"]
    .shift(2)
)

df["mv_growth_2y"] = (
    df["current_market_value_eur"]
    / df["previous_previous_market_value"]
    - 1
)


# ------------------------------------------------------------
# 6. TWO-YEAR MARKET VALUE CHANGE
# ------------------------------------------------------------

df["mv_change_2y_pct"] = (
    df["current_market_value_eur"]
    / df["previous_previous_market_value"]
    - 1
)


# ------------------------------------------------------------
# 7. BREAKTHROUGH FLAG
# ------------------------------------------------------------
#
# Definition:
#
# Previous season < 450 minutes
# AND current season >= 900 minutes
#
# This is deliberately simple.
# We'll test other definitions later.

df["breakthrough_flag"] = (
    (df["previous_minutes"] < 450)
    & (df["minutes_played"] >= 900)
    & df["previous_minutes"].notna()
).astype(int)


# ------------------------------------------------------------
# 8. MINUTES SHARE OF TEAM
# ------------------------------------------------------------
#
# Only possible if team minutes / team information exists.
#
# We DON'T invent this if the dataset lacks the necessary data.

team_minutes_candidates = [
    "team_minutes",
    "club_minutes",
    "total_team_minutes",
]

team_minutes_col = next(
    (
        c
        for c in team_minutes_candidates
        if c in df.columns
    ),
    None
)

if team_minutes_col:

    df["minutes_share_of_team"] = (
        df["minutes_played"]
        / df[team_minutes_col]
    )

else:

    df["minutes_share_of_team"] = np.nan

    print(
        "⚠️ Cannot derive minutes_share_of_team "
        "from current dataset"
    )


# ------------------------------------------------------------
# 9. POSITION-RELATIVE PERFORMANCE
# ------------------------------------------------------------

if "expected_goals_per_90" in df.columns:

    df["xg90_position_percentile"] = (
        df.groupby(
            ["season", "position"]
        )["expected_goals_per_90"]
        .rank(pct=True)
    )

else:

    df["xg90_position_percentile"] = np.nan


if "assists_per_90" in df.columns:

    df["a90_position_percentile"] = (
        df.groupby(
            ["season", "position"]
        )["assists_per_90"]
        .rank(pct=True)
    )

else:

    df["a90_position_percentile"] = np.nan


# ============================================================
# COVERAGE REPORT
# ============================================================

candidate_features = [
    "minutes_growth_1y",
    "starts_growth_1y",
    "appearances_growth_1y",
    "assists_per_90_growth_1y",
    "expected_goals_per_90_growth_1y",
    "expected_assists_per_90_growth_1y",
    "mv_growth_2y",
    "mv_change_2y_pct",
    "breakthrough_flag",
    "minutes_share_of_team",
    "xg90_position_percentile",
    "a90_position_percentile",
]


print("\n" + "=" * 70)
print("FEATURE COVERAGE")
print("=" * 70)

rows = []

for feature in candidate_features:

    if feature not in df.columns:
        continue

    coverage = df[feature].notna().mean()

    rows.append({
        "feature": feature,
        "coverage_pct": coverage * 100,
        "missing": df[feature].isna().sum(),
        "unique_values": df[feature].nunique(),
    })

    print(
        f"{feature:<40} "
        f"{coverage * 100:6.2f}% coverage"
    )


coverage_df = pd.DataFrame(rows)


# ============================================================
# COVERAGE BY SEASON
# ============================================================

print("\n" + "=" * 70)
print("COVERAGE BY SEASON")
print("=" * 70)

for feature in candidate_features:

    if feature not in df.columns:
        continue

    print(f"\n{feature}")

    coverage_by_season = (
        df.groupby("season")[feature]
        .apply(
            lambda x: x.notna().mean() * 100
        )
    )

    print(
        coverage_by_season
        .round(2)
        .to_string()
    )


# ============================================================
# BREAKTHROUGH COUNTS
# ============================================================

print("\n" + "=" * 70)
print("BREAKTHROUGH COUNTS")
print("=" * 70)

if "breakthrough_flag" in df.columns:

    print(
        df["breakthrough_flag"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nBy season:")

    print(
        pd.crosstab(
            df["season"],
            df["breakthrough_flag"]
        ).to_string()
    )


# ============================================================
# CORRELATION WITH TARGET
# ============================================================

print("\n" + "=" * 70)
print("CORRELATION WITH TARGET")
print("=" * 70)

if "log_value_change" in df.columns:

    correlations = []

    for feature in candidate_features:

        if feature not in df.columns:
            continue

        valid = df[
            [feature, "log_value_change"]
        ].dropna()

        if len(valid) < 20:

            corr = np.nan

        else:

            corr = valid[feature].corr(
                valid["log_value_change"]
            )

        correlations.append({
            "feature": feature,
            "correlation": corr,
            "n": len(valid)
        })

    corr_df = (
        pd.DataFrame(correlations)
        .sort_values(
            "correlation",
            key=lambda x: x.abs(),
            ascending=False
        )
    )

    print(
        corr_df.to_string(index=False)
    )

else:

    print(
        "⚠️ log_value_change not found"
    )


# ============================================================
# SAVE
# ============================================================

coverage_df.to_csv(
    OUTPUT,
    index=False
)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print("\nSaved diagnostics to:")
print(OUTPUT)

print("\nNext:")
print(
    "Send me the entire terminal output."
)

print(
    "We'll decide which features are actually worth building."
)