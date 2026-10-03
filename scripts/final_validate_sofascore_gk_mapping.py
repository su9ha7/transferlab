import pandas as pd
import duckdb
from pathlib import Path
from rapidfuzz import fuzz
import unicodedata
import re
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# ACTUAL PROJECT ROOT
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

MAPPING = ROOT / "data" / "processed" / "sofascore_transfermarkt_gk_mapping_validated.csv"
DB = ROOT / "data" / "raw" / "transfermarket" / "transfermarkt-datasets.duckdb"
OUTPUT = ROOT / "data" / "processed" / "sofascore_transfermarkt_gk_mapping_final.csv"


# ============================================================
# NAME NORMALIZATION
# ============================================================

def normalize_name(name):
    if pd.isna(name):
        return ""

    name = str(name).lower()
    name = unicodedata.normalize("NFKD", name)

    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    return re.sub(r"[^a-z0-9]", "", name)


# ============================================================
# CHECK PATHS
# ============================================================

print("Project root:", ROOT)
print("Mapping:", MAPPING)
print("Mapping exists:", MAPPING.exists())
print("Database:", DB)
print("Database exists:", DB.exists())

if not MAPPING.exists():
    raise FileNotFoundError(
        f"\nMapping file not found:\n{MAPPING}"
    )

if not DB.exists():
    raise FileNotFoundError(
        f"\nDatabase not found:\n{DB}"
    )


# ============================================================
# LOAD MAPPING
# ============================================================

print("\nLoading mapping...")

df = pd.read_csv(MAPPING)

print("Mapping rows:", len(df))


# ============================================================
# LOAD TRANSFERMARKT DATABASE
# ============================================================

print("Loading Transfermarkt database...")

con = duckdb.connect(
    str(DB),
    read_only=True
)


# ============================================================
# PLAYER IDENTITY
# ============================================================

players = con.execute("""
    SELECT
        player_id,
        name
    FROM players
""").df()


# ============================================================
# PREMIER LEAGUE SEASON EVIDENCE
# ============================================================

appearances = con.execute("""
    SELECT
        a.player_id,
        g.season,
        COUNT(*) AS appearances,
        SUM(a.minutes_played) AS minutes
    FROM appearances a
    JOIN games g
        ON CAST(a.game_id AS VARCHAR)
         = CAST(g.game_id AS VARCHAR)
    WHERE
        a.competition_id = 'GB1'
        AND g.competition_id = 'GB1'
        AND g.season BETWEEN '2020' AND '2025'
    GROUP BY
        a.player_id,
        g.season
""").df()

con.close()


# ============================================================
# PREPARE DATA TYPES
# ============================================================

print("Running validation...")

df["transfermarkt_player_id"] = pd.to_numeric(
    df["transfermarkt_player_id"],
    errors="coerce"
)

players["player_id"] = pd.to_numeric(
    players["player_id"],
    errors="coerce"
)

appearances["player_id"] = pd.to_numeric(
    appearances["player_id"],
    errors="coerce"
)

df["season"] = df["season"].astype(str)
appearances["season"] = appearances["season"].astype(str)


# ============================================================
# MERGE TRANSFERMARKT PLAYER NAME
# ============================================================

df = df.merge(
    players,
    left_on="transfermarkt_player_id",
    right_on="player_id",
    how="left"
)

df.rename(
    columns={"name": "transfermarkt_name_tm"},
    inplace=True
)


# ============================================================
# MERGE PL APPEARANCE EVIDENCE
# ============================================================

df = df.merge(
    appearances,
    left_on=["transfermarkt_player_id", "season"],
    right_on=["player_id", "season"],
    how="left",
    suffixes=("", "_appearance")
)


# ============================================================
# NAME SIMILARITY
# ============================================================

df["sofascore_name_norm"] = df[
    "sofascore_name"
].apply(normalize_name)

df["transfermarkt_name_norm"] = df[
    "transfermarkt_name_tm"
].apply(normalize_name)

df["name_similarity"] = df.apply(
    lambda row: fuzz.ratio(
        row["sofascore_name_norm"],
        row["transfermarkt_name_norm"]
    )
    if row["transfermarkt_name_norm"]
    else 0,
    axis=1
)


# ============================================================
# VALIDATION CHECKS
# ============================================================

df["id_exists"] = df[
    "transfermarkt_name_tm"
].notna()

df["pl_season_evidence"] = df[
    "appearances"
].notna()


# ============================================================
# FINAL STATUS
# ============================================================

def validate(row):

    if not row["id_exists"]:
        return "FAIL_ID_NOT_FOUND"

    if row["match_status"] == "CONFIRMED_MANUAL":
        return "VALIDATED_MANUAL"

    if not row["pl_season_evidence"]:
        return "REVIEW_NO_PL_APPEARANCE"

    if row["name_similarity"] >= 70:
        return "VALIDATED"

    return "REVIEW_NAME"


df["final_validation"] = df.apply(
    validate,
    axis=1
)


# ============================================================
# SAVE
# ============================================================

columns = [
    "sofascore_player_id",
    "sofascore_name",
    "season",
    "sofascore_team",
    "transfermarkt_player_id",
    "transfermarkt_name_tm",
    "match_status",
    "match_score",
    "match_reason",
    "name_similarity",
    "appearances",
    "minutes",
    "id_exists",
    "pl_season_evidence",
    "final_validation"
]

df[columns].to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# RESULTS
# ============================================================

print("\n===================================")
print("FINAL MAPPING VALIDATION")
print("===================================")

print("\nValidation counts:")
print(
    df["final_validation"].value_counts()
)

print("\nPotential issues:")

issues = df[
    ~df["final_validation"].isin(
        ["VALIDATED", "VALIDATED_MANUAL"]
    )
]

if len(issues) == 0:
    print("NONE")
else:
    print(
        issues[
            [
                "sofascore_name",
                "season",
                "sofascore_team",
                "transfermarkt_player_id",
                "transfermarkt_name_tm",
                "name_similarity",
                "appearances",
                "final_validation"
            ]
        ].to_string(index=False)
    )

print("\nSaved:")
print(OUTPUT)