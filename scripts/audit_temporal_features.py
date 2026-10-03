import pandas as pd
import numpy as np
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

BASE = f"{_REPO_ROOT}/data/processed"

SOURCE_FILE = BASE + "/ml_ready_dataset_per90_enriched.csv"
CONTEXT_FILE = BASE + "/claude_style_features_context.csv"

OUTPUT_FILE = BASE + "/temporal_feature_audit.csv"


# ============================================================
# LOAD
# ============================================================

source = pd.read_csv(SOURCE_FILE)
context = pd.read_csv(CONTEXT_FILE)

print("Source shape:", source.shape)
print("Context shape:", context.shape)


# ============================================================
# SAME 41 FEATURES
# ============================================================

features = [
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


# ============================================================
# BASIC CHECKS
# ============================================================

print("\n" + "=" * 70)
print("BASIC TEMPORAL AUDIT")
print("=" * 70)

print("\nColumns in context dataset:")
print(list(context.columns))


print("\nSeason distribution:")

if "season" in context.columns:
    print(
        context["season"]
        .value_counts()
        .sort_index()
    )


# ============================================================
# FEATURE AVAILABILITY BY SEASON
# ============================================================

print("\n" + "=" * 70)
print("FEATURE AVAILABILITY BY SEASON")
print("=" * 70)

df = context.copy()

df["season_num"] = pd.to_numeric(
    df["season"],
    errors="coerce"
)


availability_rows = []


for feature in features:

    if feature not in df.columns:
        availability_rows.append({
            "feature": feature,
            "status": "MISSING",
        })

        continue


    for season in sorted(
        df["season_num"].dropna().unique()
    ):

        subset = df[
            df["season_num"] == season
        ]

        observed = subset[feature].notna().sum()

        total = len(subset)

        availability_rows.append({

            "feature": feature,

            "season": int(season),

            "observed": observed,

            "total": total,

            "coverage_pct": (
                observed / total * 100
                if total > 0
                else np.nan
            ),

        })


availability_df = pd.DataFrame(
    availability_rows
)


print(
    availability_df
    .to_string(index=False)
)


# ============================================================
# FEATURE / TARGET CORRELATION CHECK
# ============================================================

print("\n" + "=" * 70)
print("FEATURE / TARGET CORRELATIONS")
print("=" * 70)

target = "log_value_change"

correlation_rows = []


if target in df.columns:

    for feature in features:

        if feature not in df.columns:
            continue

        valid = df[
            [feature, target]
        ].dropna()

        if len(valid) < 10:
            correlation = np.nan

        else:
            correlation = (
                valid[feature]
                .corr(valid[target])
            )


        correlation_rows.append({

            "feature": feature,

            "valid_rows": len(valid),

            "correlation_with_target":
                correlation,

        })


correlation_df = pd.DataFrame(
    correlation_rows
)

print(
    correlation_df
    .sort_values(
        "correlation_with_target",
        key=lambda x: x.abs(),
        ascending=False
    )
    .to_string(index=False)
)


# ============================================================
# UNIQUE VALUES / POSSIBLE AGGREGATE CHECK
# ============================================================

print("\n" + "=" * 70)
print("FEATURE STRUCTURE")
print("=" * 70)

structure_rows = []


for feature in features:

    if feature not in df.columns:
        continue

    series = df[feature]

    structure_rows.append({

        "feature": feature,

        "dtype": str(series.dtype),

        "unique_values": series.nunique(),

        "missing_pct":
            series.isna().mean() * 100,

        "min":
            series.min()
            if pd.api.types.is_numeric_dtype(series)
            else np.nan,

        "max":
            series.max()
            if pd.api.types.is_numeric_dtype(series)
            else np.nan,

    })


structure_df = pd.DataFrame(
    structure_rows
)


print(
    structure_df.to_string(
        index=False
    )
)


# ============================================================
# SPECIFIC FEATURES WE CARE ABOUT
# ============================================================

important_features = [
    "current_market_value_eur",
    "age",
    "average_league_position",
    "minutes_played",
    "appearances",
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


print("\n" + "=" * 70)
print("IMPORTANT FEATURE CHECK")
print("=" * 70)


for feature in important_features:

    if feature not in df.columns:
        print(
            f"\n{feature}: MISSING"
        )
        continue


    print(
        f"\n{feature}"
    )

    print(
        "Coverage by season:"
    )

    coverage = (
        df
        .groupby("season_num")[feature]
        .agg(
            observed="count",
            total="size"
        )
    )

    coverage["coverage_pct"] = (
        coverage["observed"]
        / coverage["total"]
        * 100
    )

    print(coverage)


# ============================================================
# CHECK WHETHER FEATURES HAVE FUTURE-SEASON VALUES
# ============================================================

print("\n" + "=" * 70)
print("PLAYER-SEASON ORDER CHECK")
print("=" * 70)

if "player_name" in df.columns:

    ordered = df.sort_values(
        ["player_name", "season_num"]
    )

    print(
        "\nExample player histories:"
    )

    example_players = (
        ordered["player_name"]
        .dropna()
        .drop_duplicates()
        .head(10)
        .tolist()
    )

    for player in example_players:

        player_df = ordered[
            ordered["player_name"] == player
        ]

        print("\n" + str(player))

        cols = [
            "season_num",
            "current_market_value_eur",
            "mv_change_1y_pct",
            "minutes_played",
            "next_market_value_eur"
        ]

        cols = [
            c for c in cols
            if c in player_df.columns
        ]

        print(
            player_df[cols]
            .to_string(index=False)
        )


# ============================================================
# SAVE
# ============================================================

availability_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 70)
print("AUDIT SAVED")
print("=" * 70)

print(OUTPUT_FILE)