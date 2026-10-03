import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "data" / "processed" / "ml_ready_dataset_per90_enriched.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "claude_style_features.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("BUILDING CLEAN CLAUDE-STYLE FEATURE SET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Original shape: {df.shape}")


# ============================================================
# HELPER
# ============================================================

features = {}


def add_feature(name, column):
    """Add a feature only if the source column exists."""
    if column in df.columns:
        features[name] = df[column]


# ============================================================
# UNIVERSAL FEATURES
# ============================================================

print("\nAdding universal features...")

add_feature("current_market_value_eur", "current_market_value_eur")
add_feature("age", "age")
add_feature("average_league_position", "average_league_position")
add_feature("minutes_played", "pl_timePlayed")
add_feature("appearances", "appearances")

add_feature("assists_per_90", "assists_per_90")
add_feature("expected_goals_per_90", "pl_expectedGoals_per90")
add_feature("expected_assists_per_90", "pl_expectedAssists_per90")

# Non-penalty goals if available
add_feature("non_penalty_goals_per_90", "non_penalty_goals_per90")


# ============================================================
# POSITION ONE-HOT
# ============================================================

print("Adding position indicators...")

if "position" in df.columns:
    for pos in ["Attack", "Midfield", "Defender", "Goalkeeper"]:
        features[f"pos_{pos}"] = (
            df["position"].astype(str).str.lower()
            == pos.lower()
        ).astype(int)


# ============================================================
# POSITION-SPECIFIC FEATURES
# ============================================================

print("Adding position-specific features...")


# -------------------------
# ATTACKERS
# -------------------------

attack_features = {
    "attack_shots_per_90": "pl_totalShots_per90",
    "attack_shots_on_target_per_90": "pl_shotsOnTargetIncGoals_per90",
    "attack_touches_box_per_90": "pl_totalTouchesInOppositionBox_per90",
    "attack_successful_dribbles_per_90": "pl_successfulDribbles_per90",
    "attack_unsuccessful_dribbles_per_90": "pl_unsuccessfulDribbles_per90",
}

for new_name, source_col in attack_features.items():
    if source_col in df.columns:
        features[new_name] = df[source_col].where(
            df["position"].astype(str).str.lower() == "attack"
        )


# -------------------------
# MIDFIELDERS
# -------------------------

midfield_features = {
    "midfield_key_passes_per_90": "pl_keyPassesAttemptAssists_per90",
    "midfield_through_balls_per_90": "pl_throughBalls_per90",
    "midfield_passes_per_90": "pl_successfulShortPasses_per90",
    "midfield_recoveries_per_90": "pl_recoveries_per90",
    "midfield_tackles_won_per_90": "pl_tacklesWon_per90",
    "midfield_ground_duels_won_per_90": "pl_groundDuelsWon_per90",
    "midfield_ground_duels_per_90": "pl_groundDuels_per90",
}

for new_name, source_col in midfield_features.items():
    if source_col in df.columns:
        features[new_name] = df[source_col].where(
            df["position"].astype(str).str.lower() == "midfield"
        )


# -------------------------
# DEFENDERS
# -------------------------

defender_features = {
    "defender_tackles_won_per_90": "pl_tacklesWon_per90",
    "defender_interceptions_per_90": "pl_interceptions_per90",
    "defender_clearances_per_90": "pl_totalClearances_per90",
    "defender_aerial_duels_won_per_90": "pl_aerialDuelsWon_per90",
    "defender_aerial_duels_per_90": "pl_aerialDuels_per90",
    "defender_ground_duels_won_per_90": "pl_groundDuelsWon_per90",
    "defender_ground_duels_per_90": "pl_groundDuels_per90",
    "defender_passes_per_90": "pl_successfulShortPasses_per90",
}

for new_name, source_col in defender_features.items():
    if source_col in df.columns:
        features[new_name] = df[source_col].where(
            df["position"].astype(str).str.lower() == "defender"
        )


# -------------------------
# GOALKEEPERS
# -------------------------

goalkeeper_features = {
    "goalkeeper_saves_per_90": "saves_per_90",
    "goalkeeper_goals_prevented_per_90": "goals_prevented_per_90",
    "goalkeeper_clean_sheet_pct": "clean_sheet_pct",
    "goalkeeper_high_claims_per_90": "high_claims_per_90",
    "goalkeeper_punches_per_90": "punches_per_90",
    "goalkeeper_long_ball_accuracy": "accurateLongBallsPercentage",
}

for new_name, source_col in goalkeeper_features.items():
    if source_col in df.columns:
        features[new_name] = df[source_col].where(
            df["position"].astype(str).str.lower() == "goalkeeper"
        )


# ============================================================
# BUILD FEATURE DATAFRAME
# ============================================================

feature_df = pd.DataFrame(features, index=df.index)


# ============================================================
# TARGETS / IDENTIFIERS
# ============================================================

for col in ["player_name", "player", "season", "position", "next_market_value_eur"]:
    if col in df.columns:
        feature_df[col] = df[col]


# ============================================================
# LOG-RATIO TARGET
# ============================================================

if (
    "next_market_value_eur" in df.columns
    and "current_market_value_eur" in df.columns
):

    current = pd.to_numeric(
        df["current_market_value_eur"],
        errors="coerce"
    )

    next_value = pd.to_numeric(
        df["next_market_value_eur"],
        errors="coerce"
    )

    valid = (current > 0) & (next_value > 0)

    feature_df["log_value_change"] = np.nan

    feature_df.loc[valid, "log_value_change"] = (
        np.log(next_value[valid])
        - np.log(current[valid])
    )


# ============================================================
# CLEAN NUMERIC VALUES
# ============================================================

numeric_cols = feature_df.select_dtypes(
    include=[np.number]
).columns

feature_df[numeric_cols] = feature_df[numeric_cols].replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# REMOVE COMPLETELY EMPTY COLUMNS
# ============================================================

empty_cols = [
    col
    for col in feature_df.columns
    if feature_df[col].isna().all()
]

if empty_cols:
    print("\nRemoving completely empty columns:")
    for col in empty_cols:
        print(" -", col)

    feature_df = feature_df.drop(columns=empty_cols)


# ============================================================
# SAVE
# ============================================================

feature_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

id_cols = [
    "player_name",
    "player",
    "season",
    "position",
    "next_market_value_eur",
    "log_value_change",
]

model_features = [
    c for c in feature_df.columns
    if c not in id_cols
]


print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print(f"Output shape: {feature_df.shape}")
print(f"Model features: {len(model_features)}")

print("\nFEATURES:")
for i, col in enumerate(model_features, 1):
    print(f"{i:2}. {col}")

print("\nPosition counts:")
if "position" in feature_df.columns:
    print(feature_df["position"].value_counts())

print(f"\nSaved to:")
print(OUTPUT_FILE)