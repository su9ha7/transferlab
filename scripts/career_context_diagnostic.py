import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

DB_PATH = (
    ROOT
    / "data"
    / "raw"
    / "transfermarket"
    / "transfermarkt-datasets.duckdb"
)

ML_PATH = (
    ROOT
    / "data"
    / "processed"
    / "market_acceleration_features_2020_2024.csv"
)

OUT_PATH = (
    ROOT
    / "data"
    / "processed"
    / "career_context_features_2020_2024.csv"
)


# ============================================================
# LOAD EXISTING DATA
# ============================================================

print("=" * 70)
print("CAREER / DEVELOPMENT CONTEXT DIAGNOSTIC")
print("=" * 70)

ml = pd.read_csv(ML_PATH)

print(f"\nML rows: {len(ml):,}")


# ============================================================
# DETECT PLAYER NAME COLUMN
# ============================================================

if "player" in ml.columns:
    PLAYER_COL = "player"

elif "player_name" in ml.columns:
    PLAYER_COL = "player_name"

elif "name" in ml.columns:
    PLAYER_COL = "name"

else:
    raise ValueError(
        "Could not find player-name column.\n"
        f"Available columns:\n{list(ml.columns)}"
    )

# Standardize internally
ml["player"] = ml[PLAYER_COL]


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required = [
    "player",
    "season",
    "tm_player_id",
    "current_market_value_eur",
    "next_market_value_eur",
]

missing = [
    c for c in required
    if c not in ml.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


ml["season"] = pd.to_numeric(
    ml["season"],
    errors="coerce"
)

ml["tm_player_id"] = pd.to_numeric(
    ml["tm_player_id"],
    errors="coerce"
)


# ============================================================
# SEASON CUTOFF
# ============================================================

# Season 2021 -> June 30, 2022
# Season 2022 -> June 30, 2023
# etc.

ml["cutoff"] = pd.to_datetime(
    (ml["season"] + 1)
    .astype(int)
    .astype(str)
    + "-06-30"
)


print("\nSeason counts:")

print(
    ml["season"]
    .value_counts()
    .sort_index()
)


# ============================================================
# CONNECT TO TRANSFERMARKT
# ============================================================

print("\nConnecting to Transfermarkt DuckDB...")

con = duckdb.connect(
    str(DB_PATH),
    read_only=True
)

print("Connected.")


# ============================================================
# LOAD APPEARANCES
# ============================================================

print("\nLoading appearances...")

appearances = con.execute(
    """
    SELECT
        a.player_id,
        CAST(a.date AS DATE) AS date,
        a.player_club_id,
        a.goals,
        a.assists
    FROM appearances a
    WHERE a.player_id IS NOT NULL
      AND a.date IS NOT NULL
    """
).fetchdf()

appearances["date"] = pd.to_datetime(
    appearances["date"]
)

print(
    f"Appearance rows: "
    f"{len(appearances):,}"
)


# ============================================================
# LOAD PLAYER DOB
# ============================================================

print("\nLoading player birth dates...")

players = con.execute(
    """
    SELECT
        player_id,
        date_of_birth
    FROM players
    WHERE player_id IS NOT NULL
    """
).fetchdf()

players["date_of_birth"] = pd.to_datetime(
    players["date_of_birth"],
    errors="coerce"
)

print(
    f"Player DOB rows: "
    f"{len(players):,}"
)


# ============================================================
# BUILD CAREER FEATURES
# ============================================================

print("\nBuilding career features...")

results = []


for i, row in ml.iterrows():

    player_id = row["tm_player_id"]
    cutoff = row["cutoff"]

    if pd.isna(player_id):
        continue


    # --------------------------------------------------------
    # Player appearances available before cutoff
    # --------------------------------------------------------

    player_apps = appearances[
        (appearances["player_id"] == player_id)
        &
        (appearances["date"] <= cutoff)
    ].copy()


    # --------------------------------------------------------
    # Career accumulation
    # --------------------------------------------------------

    career_apps = len(player_apps)

    career_goals = (
        pd.to_numeric(
            player_apps["goals"],
            errors="coerce"
        )
        .fillna(0)
        .sum()
    )

    career_assists = (
        pd.to_numeric(
            player_apps["assists"],
            errors="coerce"
        )
        .fillna(0)
        .sum()
    )

    career_clubs = (
        player_apps["player_club_id"]
        .nunique()
    )


    # --------------------------------------------------------
    # Recent 365-day activity
    # --------------------------------------------------------

    recent_start = (
        cutoff
        - pd.Timedelta(days=365)
    )

    recent_apps = player_apps[
        player_apps["date"] > recent_start
    ].copy()

    apps_last_365d = len(recent_apps)

    goals_last_365d = (
        pd.to_numeric(
            recent_apps["goals"],
            errors="coerce"
        )
        .fillna(0)
        .sum()
    )

    assists_last_365d = (
        pd.to_numeric(
            recent_apps["assists"],
            errors="coerce"
        )
        .fillna(0)
        .sum()
    )


    # --------------------------------------------------------
    # Senior debut / career length
    # --------------------------------------------------------

    if len(player_apps) > 0:

        first_date = (
            player_apps["date"]
            .min()
        )

        days_since_debut = (
            cutoff - first_date
        ).days

        career_years = (
            days_since_debut / 365.25
        )

    else:

        first_date = pd.NaT
        days_since_debut = np.nan
        career_years = np.nan


    # --------------------------------------------------------
    # Age at senior debut
    # --------------------------------------------------------

    dob_row = players.loc[
        players["player_id"] == player_id,
        "date_of_birth"
    ]

    if (
        len(dob_row) > 0
        and pd.notna(dob_row.iloc[0])
        and pd.notna(first_date)
    ):

        dob = dob_row.iloc[0]

        age_at_debut = (
            (first_date - dob).days
            / 365.25
        )

    else:

        age_at_debut = np.nan


    # --------------------------------------------------------
    # Career scoring rates
    # --------------------------------------------------------

    if career_apps > 0:

        career_goals_per_app = (
            career_goals / career_apps
        )

        career_assists_per_app = (
            career_assists / career_apps
        )

    else:

        career_goals_per_app = np.nan
        career_assists_per_app = np.nan


    # --------------------------------------------------------
    # Recent scoring rates
    # --------------------------------------------------------

    if apps_last_365d > 0:

        recent_goals_per_app = (
            goals_last_365d
            / apps_last_365d
        )

        recent_assists_per_app = (
            assists_last_365d
            / apps_last_365d
        )

    else:

        recent_goals_per_app = np.nan
        recent_assists_per_app = np.nan


    # --------------------------------------------------------
    # Recent responsibility growth
    # --------------------------------------------------------

    if career_apps > 0:

        recent_app_share = (
            apps_last_365d
            / career_apps
        )

    else:

        recent_app_share = np.nan


    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    results.append({

        "player": row["player"],
        "season": row["season"],
        "tm_player_id": player_id,
        "cutoff": cutoff,

        # Career accumulation
        "tm_career_apps_to_date":
            career_apps,

        "tm_career_goals_to_date":
            career_goals,

        "tm_career_assists_to_date":
            career_assists,

        # Recent development
        "tm_apps_last_365d":
            apps_last_365d,

        "tm_goals_last_365d":
            goals_last_365d,

        "tm_assists_last_365d":
            assists_last_365d,

        # Experience
        "tm_career_clubs_to_date":
            career_clubs,

        "tm_career_years":
            career_years,

        "tm_days_since_senior_debut":
            days_since_debut,

        # Development age
        "tm_age_at_senior_debut":
            age_at_debut,

        # Career scoring rates
        "tm_career_goals_per_app":
            career_goals_per_app,

        "tm_career_assists_per_app":
            career_assists_per_app,

        # Recent scoring rates
        "tm_recent_goals_per_app":
            recent_goals_per_app,

        "tm_recent_assists_per_app":
            recent_assists_per_app,

        # Responsibility growth
        "tm_recent_app_share":
            recent_app_share,
    })


career = pd.DataFrame(results)


# ============================================================
# MERGE
# ============================================================

print("\nMerging career features...")

feature_cols = [

    "tm_career_apps_to_date",
    "tm_career_goals_to_date",
    "tm_career_assists_to_date",

    "tm_apps_last_365d",
    "tm_goals_last_365d",
    "tm_assists_last_365d",

    "tm_career_clubs_to_date",
    "tm_career_years",
    "tm_days_since_senior_debut",

    "tm_age_at_senior_debut",

    "tm_career_goals_per_app",
    "tm_career_assists_per_app",

    "tm_recent_goals_per_app",
    "tm_recent_assists_per_app",

    "tm_recent_app_share",
]


merged = ml.merge(
    career[
        [
            "player",
            "season",
            "tm_player_id"
        ]
        + feature_cols
    ],
    on=[
        "player",
        "season",
        "tm_player_id"
    ],
    how="left"
)


# ============================================================
# COVERAGE
# ============================================================

print("\n")
print("=" * 70)
print("FEATURE COVERAGE")
print("=" * 70)

for col in feature_cols:

    coverage = (
        merged[col]
        .notna()
        .mean()
        * 100
    )

    print(
        f"{col:<38}"
        f"{coverage:6.1f}%"
    )


# ============================================================
# BREAKOUT TARGET
# ============================================================

merged["actual_multiple"] = (
    merged["next_market_value_eur"]
    /
    merged["current_market_value_eur"]
)

merged["breakout_2x"] = (
    merged["actual_multiple"] >= 2
).astype(int)


# ============================================================
# BREAKOUT VS NON-BREAKOUT
# ============================================================

print("\n")
print("=" * 70)
print("CAREER FEATURES — BREAKOUT vs NON-BREAKOUT")
print("=" * 70)

for col in feature_cols:

    breakout = merged.loc[
        merged["breakout_2x"] == 1,
        col
    ].dropna()

    non_breakout = merged.loc[
        merged["breakout_2x"] == 0,
        col
    ].dropna()

    if (
        len(breakout) == 0
        or len(non_breakout) == 0
    ):
        continue

    print(f"\n{col}")

    print(
        f"  Non-breakout: "
        f"median={non_breakout.median():.3f}, "
        f"mean={non_breakout.mean():.3f}"
    )

    print(
        f"  Breakout:     "
        f"median={breakout.median():.3f}, "
        f"mean={breakout.mean():.3f}"
    )


# ============================================================
# KNOWN BREAKOUT / LARGE-ERROR PLAYERS
# ============================================================

known_players = [

    "Moisés Caicedo",
    "Cole Palmer",
    "Bukayo Saka",
    "Kobbie Mainoo",
    "Alexis Mac Allister",
    "Martin Ødegaard",
    "Rodri",
    "Alexander Isak",
    "Gabriel Martinelli",
    "Ryan Gravenberch",
    "Morgan Rogers",
    "Pedro Neto",
    "Gabriel Jesus",

]


known = merged[
    merged["player"].isin(
        known_players
    )
].copy()


print("\n")
print("=" * 70)
print("KNOWN BREAKOUT / LARGE-ERROR PLAYERS")
print("=" * 70)


if len(known) > 0:

    print(
        known[
            [
                "player",
                "season",
                "current_market_value_eur",
                "next_market_value_eur",
                "actual_multiple",
            ]
            + feature_cols
        ]
        .sort_values(
            ["player", "season"]
        )
        .to_string(index=False)
    )

else:

    print(
        "No exact player-name matches found."
    )


# ============================================================
# SAVE
# ============================================================

merged.to_csv(
    OUT_PATH,
    index=False
)


print("\n")
print("=" * 70)
print("DONE")
print("=" * 70)

print(
    f"\nSaved:\n{OUT_PATH}"
)

print(
    f"\nFinal shape: {merged.shape}"
)


# ============================================================
# CLOSE DATABASE
# ============================================================

con.close()