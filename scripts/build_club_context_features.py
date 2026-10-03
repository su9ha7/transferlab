import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    f"{_REPO_ROOT}"
)

DB_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "transfermarket"
    / "transfermarkt-datasets.duckdb"
)

ML_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "club_context_features_2020_2024.csv"
)


SEASONS = [2020, 2021, 2022, 2023, 2024]


# ============================================================
# SEASON DATE WINDOWS
# ============================================================

def season_start(season):
    return pd.Timestamp(
        f"{season}-07-01"
    )


def season_end(season):
    return pd.Timestamp(
        f"{season + 1}-06-30"
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

con = duckdb.connect(
    str(DB_PATH),
    read_only=True
)

appearances = con.execute(
    """
    SELECT
        player_id,
        player_club_id,
        date,
        player_name
    FROM appearances
    """
).fetchdf()

games = con.execute(
    """
    SELECT
        game_id,
        competition_id,
        date,
        home_club_id,
        away_club_id,
        home_club_goals,
        away_club_goals,
        home_club_name,
        away_club_name
    FROM games
    """
).fetchdf()

con.close()


# ============================================================
# LOAD ML DATASET
# ============================================================

ml = pd.read_csv(
    ML_PATH
)

ml["season"] = pd.to_numeric(
    ml["season"],
    errors="coerce"
).astype("Int64")

ml = ml[
    ml["season"].isin(SEASONS)
].copy()


print(
    f"ML rows:          {len(ml):,}"
)

print(
    f"Unique players:   {ml['player_name'].nunique():,}"
)

print(
    f"Appearances:      {len(appearances):,}"
)

print(
    f"Games:            {len(games):,}"
)


# ============================================================
# CLEAN DATES
# ============================================================

appearances["date"] = pd.to_datetime(
    appearances["date"],
    errors="coerce"
)

games["date"] = pd.to_datetime(
    games["date"],
    errors="coerce"
)


# ============================================================
# IMPORTANT:
# MAIN CLUB = CLUB WITH MOST APPEARANCES
# DURING THAT SEASON
# ============================================================

print("\n" + "=" * 70)
print("IDENTIFYING MAIN CLUBS")
print("=" * 70)


main_club_rows = []


for season in SEASONS:

    start = season_start(
        season
    )

    end = season_end(
        season
    )

    season_apps = appearances[
        (appearances["date"] >= start)
        &
        (appearances["date"] <= end)
    ].copy()

    # Number of appearance records
    club_counts = (
        season_apps
        .groupby(
            [
                "player_id",
                "player_club_id"
            ]
        )
        .size()
        .reset_index(
            name="appearance_count"
        )
    )

    if len(club_counts) == 0:
        continue

    # Highest appearance count = main club
    club_counts = club_counts.sort_values(
        [
            "player_id",
            "appearance_count",
            "player_club_id"
        ],
        ascending=[
            True,
            False,
            True
        ]
    )

    main = (
        club_counts
        .groupby(
            "player_id",
            as_index=False
        )
        .head(1)
        .copy()
    )

    main["season"] = season

    main_club_rows.append(
        main
    )


main_clubs = pd.concat(
    main_club_rows,
    ignore_index=True
)


print(
    f"Player-season main clubs: "
    f"{len(main_clubs):,}"
)


# ============================================================
# MATCH OUR PLAYER-SEASONS TO TRANSFERMARKT IDs
# ============================================================

# We use the mapping generated earlier.
# It is the identity mapping we already audited.

AUDIT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transfer_player_mapping_audit.csv"
)

audit = pd.read_csv(
    AUDIT_PATH
)

audit = audit[
    [
        "player_name",
        "season",
        "chosen_player_id",
        "confidence"
    ]
].copy()

audit = audit.rename(
    columns={
        "chosen_player_id":
            "transfermarkt_player_id"
    }
)


ml = ml.merge(
    audit,
    on=[
        "player_name",
        "season"
    ],
    how="left"
)


# ============================================================
# MERGE MAIN CLUB
# ============================================================

ml = ml.merge(
    main_clubs[
        [
            "player_id",
            "season",
            "player_club_id",
            "appearance_count"
        ]
    ],
    left_on=[
        "transfermarkt_player_id",
        "season"
    ],
    right_on=[
        "player_id",
        "season"
    ],
    how="left"
)


ml = ml.drop(
    columns=[
        "player_id"
    ],
    errors="ignore"
)


ml = ml.rename(
    columns={
        "player_club_id":
            "main_club_id"
    }
)


# ============================================================
# CLUB PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("BUILDING CLUB PERFORMANCE FEATURES")
print("=" * 70)


club_results = []


for season in SEASONS:

    start = season_start(
        season
    )

    end = season_end(
        season
    )

    # --------------------------------------------------------
    # Premier League games only
    # --------------------------------------------------------

    season_games = games[
        (games["date"] >= start)
        &
        (games["date"] <= end)
        &
        (games["competition_id"] == "GB1")
    ].copy()


    # --------------------------------------------------------
    # Build one row per club-game
    # --------------------------------------------------------

    home = season_games[
        [
            "game_id",
            "date",
            "home_club_id",
            "away_club_id",
            "home_club_goals",
            "away_club_goals",
            "home_club_name"
        ]
    ].copy()

    home = home.rename(
        columns={
            "home_club_id":
                "club_id",

            "away_club_id":
                "opponent_id",

            "home_club_goals":
                "goals_for",

            "away_club_goals":
                "goals_against",

            "home_club_name":
                "club_name"
        }
    )


    away = season_games[
        [
            "game_id",
            "date",
            "home_club_id",
            "away_club_id",
            "home_club_goals",
            "away_club_goals",
            "away_club_name"
        ]
    ].copy()

    away = away.rename(
        columns={
            "away_club_id":
                "club_id",

            "home_club_id":
                "opponent_id",

            "away_club_goals":
                "goals_for",

            "home_club_goals":
                "goals_against",

            "away_club_name":
                "club_name"
        }
    )


    club_games = pd.concat(
        [
            home,
            away
        ],
        ignore_index=True
    )


    if len(club_games) == 0:
        continue


    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    club_games["points"] = np.where(
        club_games["goals_for"]
        >
        club_games["goals_against"],
        3,
        np.where(
            club_games["goals_for"]
            ==
            club_games["goals_against"],
            1,
            0
        )
    )

    club_games["win"] = (
        club_games["goals_for"]
        >
        club_games["goals_against"]
    ).astype(int)


    club_games["goal_difference"] = (
        club_games["goals_for"]
        -
        club_games["goals_against"]
    )


    # --------------------------------------------------------
    # Aggregate club season
    # --------------------------------------------------------

    club_summary = (
        club_games
        .groupby(
            [
                "club_id",
                "club_name"
            ],
            as_index=False
        )
        .agg(
            club_games=(
                "game_id",
                "nunique"
            ),

            club_points=(
                "points",
                "sum"
            ),

            club_wins=(
                "win",
                "sum"
            ),

            club_goals_scored=(
                "goals_for",
                "sum"
            ),

            club_goals_conceded=(
                "goals_against",
                "sum"
            ),

            club_goal_difference=(
                "goal_difference",
                "sum"
            )
        )
    )


    club_summary[
        "season"
    ] = season


    club_summary[
        "club_points_per_game"
    ] = (
        club_summary[
            "club_points"
        ]
        /
        club_summary[
            "club_games"
        ]
    )


    club_summary[
        "club_win_rate"
    ] = (
        club_summary[
            "club_wins"
        ]
        /
        club_summary[
            "club_games"
        ]
    )


    club_summary[
        "club_goals_scored_per_game"
    ] = (
        club_summary[
            "club_goals_scored"
        ]
        /
        club_summary[
            "club_games"
        ]
    )


    club_summary[
        "club_goals_conceded_per_game"
    ] = (
        club_summary[
            "club_goals_conceded"
        ]
        /
        club_summary[
            "club_games"
        ]
    )


    club_summary[
        "club_goal_difference_per_game"
    ] = (
        club_summary[
            "club_goal_difference"
        ]
        /
        club_summary[
            "club_games"
        ]
    )


    club_results.append(
        club_summary
    )


club_performance = pd.concat(
    club_results,
    ignore_index=True
)


# ============================================================
# EUROPEAN COMPETITION EXPOSURE
# ============================================================

print(
    "\n" +
    "=" * 70
)

print(
    "BUILDING EUROPEAN EXPOSURE FEATURES"
)

print(
    "=" * 70
)


EUROPEAN_COMPETITIONS = {
    "CL",
    "CLQ",
    "EL",
    "ELQ",
    "ECL",
    "ECLQ"
}


europe_results = []


for season in SEASONS:

    start = season_start(
        season
    )

    end = season_end(
        season
    )

    european_games = games[
        (games["date"] >= start)
        &
        (games["date"] <= end)
        &
        (
            games["competition_id"]
            .isin(
                EUROPEAN_COMPETITIONS
            )
        )
    ].copy()


    if len(european_games) == 0:
        continue


    # Home clubs
    home = european_games[
        [
            "game_id",
            "home_club_id"
        ]
    ].rename(
        columns={
            "home_club_id":
                "club_id"
        }
    )


    # Away clubs
    away = european_games[
        [
            "game_id",
            "away_club_id"
        ]
    ].rename(
        columns={
            "away_club_id":
                "club_id"
        }
    )


    club_europe = pd.concat(
        [
            home,
            away
        ],
        ignore_index=True
    )


    summary = (
        club_europe
        .groupby(
            "club_id",
            as_index=False
        )
        .agg(
            club_european_games=(
                "game_id",
                "nunique"
            )
        )
    )


    summary["season"] = season

    summary[
        "club_european_flag"
    ] = (
        summary[
            "club_european_games"
        ]
        > 0
    ).astype(int)


    europe_results.append(
        summary
    )


if len(europe_results) > 0:

    european_summary = pd.concat(
        europe_results,
        ignore_index=True
    )

else:

    european_summary = pd.DataFrame(
        columns=[
            "club_id",
            "season",
            "club_european_games",
            "club_european_flag"
        ]
    )


# ============================================================
# MERGE CLUB FEATURES
# ============================================================

club_features = ml[
    [
        "player_name",
        "season",
        "transfermarkt_player_id",
        "main_club_id",
        "appearance_count"
    ]
].copy()


club_features = club_features.merge(
    club_performance,
    left_on=[
        "main_club_id",
        "season"
    ],
    right_on=[
        "club_id",
        "season"
    ],
    how="left"
)


club_features = club_features.merge(
    european_summary,
    left_on=[
        "main_club_id",
        "season"
    ],
    right_on=[
        "club_id",
        "season"
    ],
    how="left",
    suffixes=(
        "",
        "_europe"
    )
)


# ============================================================
# SELECT FINAL FEATURES
# ============================================================

FINAL_FEATURES = [
    "player_name",
    "season",

    "transfermarkt_player_id",

    "main_club_id",

    "club_points_per_game",
    "club_goal_difference_per_game",
    "club_goals_scored_per_game",
    "club_goals_conceded_per_game",
    "club_win_rate",

    "club_european_games",
    "club_european_flag"
]


club_features = club_features[
    FINAL_FEATURES
].copy()


# ============================================================
# SANITY / COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("CLUB CONTEXT COVERAGE")
print("=" * 70)


for season in SEASONS:

    temp = club_features[
        club_features["season"]
        == season
    ]

    n = len(temp)

    main_club = (
        temp[
            "main_club_id"
        ]
        .notna()
        .sum()
    )

    club_perf = (
        temp[
            "club_points_per_game"
        ]
        .notna()
        .sum()
    )

    european = (
        temp[
            "club_european_games"
        ]
        .notna()
        .sum()
    )

    print(
        f"{season}: "
        f"{n:,} rows | "
        f"main club {main_club:,} "
        f"({main_club / n * 100:.1f}%) | "
        f"club performance {club_perf:,} "
        f"({club_perf / n * 100:.1f}%) | "
        f"European data {european:,} "
        f"({european / n * 100:.1f}%)"
    )


# ============================================================
# DUPLICATE CHECK
# ============================================================

duplicates = club_features.duplicated(
    [
        "player_name",
        "season"
    ]
).sum()


print(
    "\nDuplicate player-season rows:",
    duplicates
)


print(
    "Output rows:",
    len(club_features)
)


print(
    "Expected rows:",
    len(ml)
)


# ============================================================
# SAMPLE
# ============================================================

print(
    "\n" +
    "=" * 70
)

print(
    "SAMPLE FEATURES"
)

print(
    "=" * 70
)

print(
    club_features[
        [
            "player_name",
            "season",
            "main_club_id",
            "club_points_per_game",
            "club_goal_difference_per_game",
            "club_goals_scored_per_game",
            "club_goals_conceded_per_game",
            "club_win_rate",
            "club_european_games",
            "club_european_flag"
        ]
    ]
    .head(25)
    .to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

club_features.to_csv(
    OUTPUT_PATH,
    index=False
)


print(
    "\n" +
    "=" * 70
)

print(
    "DONE"
)

print(
    "=" * 70
)

print(
    f"\nSaved:\n{OUTPUT_PATH}"
)

print(
    "\nOriginal 41-feature dataset was NOT modified."
)