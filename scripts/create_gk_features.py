import pandas as pd
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location

# ============================================================
# PATHS
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

INPUT = ROOT / "data" / "processed" / "sofascore_gk_season_stats.csv"
OUTPUT = ROOT / "data" / "processed" / "sofascore_gk_features.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("Loading SofaScore GK data...")

df = pd.read_csv(INPUT)

print("Input rows:", len(df))


# ============================================================
# HELPER: PER 90
# ============================================================

def per_90(column):
    return (df[column] / df["minutesPlayed"]) * 90


# ============================================================
# GK FEATURES
# ============================================================

# ----------------------------
# Shot stopping
# ----------------------------

df["saves_per_90"] = per_90("saves")

df["goals_conceded_per_90"] = per_90(
    "goalsConceded"
)

df["goals_prevented_per_90"] = per_90(
    "goalsPrevented"
)


# Penalty save percentage
df["penalty_save_pct"] = (
    df["penaltySave"] /
    df["penaltyFaced"].replace(0, pd.NA)
) * 100


# ----------------------------
# Clean sheets / availability
# ----------------------------

df["clean_sheet_pct"] = (
    df["cleanSheet"] /
    df["appearances"].replace(0, pd.NA)
) * 100


# ----------------------------
# Command / sweeping
# ----------------------------

df["high_claims_per_90"] = per_90(
    "highClaims"
)

df["punches_per_90"] = per_90(
    "punches"
)

df["crosses_not_claimed_per_90"] = per_90(
    "crossesNotClaimed"
)


df["successful_runs_out_pct"] = (
    df["successfulRunsOut"] /
    df["runsOut"].replace(0, pd.NA)
) * 100


# ----------------------------
# Distribution
# ----------------------------

df["accurate_final_third_passes_per_90"] = per_90(
    "accurateFinalThirdPasses"
)


# ----------------------------
# Errors
# ----------------------------

df["error_lead_to_goal_per_90"] = per_90(
    "errorLeadToGoal"
)

df["error_lead_to_shot_per_90"] = per_90(
    "errorLeadToShot"
)


# ============================================================
# SELECT FINAL FEATURES
# ============================================================

output_columns = [
    # Identity
    "season",
    "player_id",
    "player_name",
    "team",

    # Availability
    "minutesPlayed",
    "matchesStarted",

    # Shot stopping
    "saves_per_90",
    "goals_conceded_per_90",
    "goals_prevented_per_90",
    "penalty_save_pct",

    # Clean sheets
    "clean_sheet_pct",

    # Command / sweeping
    "high_claims_per_90",
    "punches_per_90",
    "crosses_not_claimed_per_90",
    "successful_runs_out_pct",

    # Distribution
    "accuratePassesPercentage",
    "accurateLongBallsPercentage",
    "accurate_final_third_passes_per_90",

    # Errors
    "error_lead_to_goal_per_90",
    "error_lead_to_shot_per_90",
]


gk_features = df[output_columns].copy()


# ============================================================
# SAVE
# ============================================================

gk_features.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# CHECK
# ============================================================

print("\n===================================")
print("GK FEATURES CREATED")
print("===================================")

print("Rows:", len(gk_features))
print("Columns:", len(gk_features.columns))

print("\nMissing values:")
print(
    gk_features.isna()
    .sum()
    .sort_values(ascending=False)
)

print("\nPreview:")
print(
    gk_features.head(10).to_string(index=False)
)

print("\nSaved:")
print(OUTPUT)