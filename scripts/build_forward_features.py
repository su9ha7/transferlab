import pandas as pd
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location

# --------------------------------------------------
# 1. Find the Forward folder
# --------------------------------------------------

base_path = Path(
    f"{_REPO_ROOT}/data/raw/pl_archive/Premier-League-Stats-main"
    "/pl_stats/players/by_position/Forward"
)

seasons = [
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
]

all_seasons = []

# --------------------------------------------------
# 2. Process each season
# --------------------------------------------------

for season in seasons:

    file_path = base_path / f"{season}_Forward_players_stats.csv"

    print(f"\nLoading: {file_path.name}")

    df = pd.read_csv(file_path)

    print("Rows:", len(df))

    # --------------------------------------------------
    # Select raw columns
    # --------------------------------------------------

    features = [
        "playerId",
        "playerName",
        "position",
        "team_name",
        "season",
        "timePlayed",

        # Finishing / shooting
        "goals",
        "expectedGoals",
        "totalShots",
        "shotsOnTargetIncGoals",
        "expectedGoalsOnTarget",
        "shotsOnTargetInBox",
        "shotsOffTargetIncWoodwork",
        "headedGoals",
        "penaltyGoals",

        # Creation
        "goalAssists",
        "expectedAssists",
        "keyPassesAttemptAssists",
        "successfulLayoffs",
        "throughBalls",

        # Attacking involvement
        "totalTouchesInOppositionBox",
        "successfulDribbles",
        "overruns",
        "foulWonPenalty",
        "offsides",

        # Ball retention
        "totalLossesOfPossession",

        # Duels
        "groundDuelsWon",
        "groundDuelsLost",
        "aerialDuelsWon",
        "aerialDuelsLost",
    ]

    df = df[features].copy()

    # --------------------------------------------------
    # 3. Calculate per-90 metrics
    # --------------------------------------------------

    per_90_columns = [
        "goals",
        "expectedGoals",
        "totalShots",
        "shotsOnTargetIncGoals",
        "expectedGoalsOnTarget",
        "shotsOnTargetInBox",
        "shotsOffTargetIncWoodwork",
        "headedGoals",
        "penaltyGoals",
        "goalAssists",
        "expectedAssists",
        "keyPassesAttemptAssists",
        "successfulLayoffs",
        "throughBalls",
        "totalTouchesInOppositionBox",
        "successfulDribbles",
        "overruns",
        "foulWonPenalty",
        "offsides",
        "totalLossesOfPossession",
    ]

    for col in per_90_columns:
        df[f"{col}_per_90"] = (
            df[col] / df["timePlayed"]
        ) * 90

    # --------------------------------------------------
    # 4. Calculate duel win percentages
    # --------------------------------------------------

    df["ground_duel_win_pct"] = (
        df["groundDuelsWon"]
        / (df["groundDuelsWon"] + df["groundDuelsLost"])
    ) * 100

    df["aerial_duel_win_pct"] = (
        df["aerialDuelsWon"]
        / (df["aerialDuelsWon"] + df["aerialDuelsLost"])
    ) * 100

    # Add season to list
    all_seasons.append(df)

# --------------------------------------------------
# 5. Combine all seasons
# --------------------------------------------------

combined = pd.concat(
    all_seasons,
    ignore_index=True
)

# --------------------------------------------------
# 6. Show results
# --------------------------------------------------

print("\n==============================")
print("COMBINED FORWARD DATA")
print("==============================")

print("Shape:", combined.shape)

print("\nRows by season:")
print(combined["season"].value_counts().sort_index())

print("\nUnique players:", combined["playerId"].nunique())

print("\nSample:")
print(
    combined[
        [
            "playerName",
            "season",
            "timePlayed",
            "goals_per_90",
            "expectedGoals_per_90",
            "totalShots_per_90",
            "shotsOnTargetIncGoals_per_90",
            "goalAssists_per_90",
            "expectedAssists_per_90",
            "totalTouchesInOppositionBox_per_90",
            "successfulDribbles_per_90",
            "ground_duel_win_pct",
            "aerial_duel_win_pct",
        ]
    ].head(10).to_string(index=False)
)