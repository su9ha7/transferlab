import pandas as pd
from pathlib import Path
import re
import unicodedata
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location

ROOT = Path(f"{_REPO_ROOT}")

ML_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ml_ready_dataset_enriched.csv"
)

SOURCE_DIR = (
    ROOT
    / "data"
    / "raw"
    / "pl_archive"
    / "Premier-League-Stats-main"
    / "pl_stats"
    / "players"
    / "by_position"
)


def normalize_name(name):

    if pd.isna(name):
        return ""

    name = unicodedata.normalize(
        "NFKD",
        str(name)
    )

    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    name = name.lower()

    name = re.sub(
        r"[^a-z0-9]+",
        " ",
        name
    )

    return re.sub(
        r"\s+",
        " ",
        name
    ).strip()


# ============================================================
# LOAD ML
# ============================================================

ml = pd.read_csv(ML_FILE)

ml["season_str"] = (
    ml["season"]
    .astype(str)
    .str.extract(r"(\d{4})")[0]
)

ml["name_norm"] = (
    ml["player_name"]
    .apply(normalize_name)
)


def map_position(position):

    position = str(position).lower().strip()

    if position == "defender":
        return "Defender"

    if position == "midfield":
        return "Midfielder"

    if position == "attack":
        return "Forward"

    return None


ml["source_position"] = (
    ml["position"]
    .apply(map_position)
)


# ============================================================
# LOAD SOURCE
# ============================================================

folders = [
    ("Defender", "Defender"),
    ("Midfielder", "Midfielder"),
    ("Forward", "Forward"),
]

frames = []

for folder, position in folders:

    for file in sorted(
        (SOURCE_DIR / folder).glob("*.csv")
    ):

        df = pd.read_csv(file)

        if df.empty:
            continue

        df["season_year"] = (
            df["season"]
            .astype(str)
            .str.extract(r"(\d{4})")[0]
        )

        df["source_position"] = position

        frames.append(df)


source = pd.concat(
    frames,
    ignore_index=True
)


# ============================================================
# FILTER SEASONS
# ============================================================

source = source[
    source["season_year"].isin(
        ["2020", "2021", "2022", "2023", "2024"]
    )
].copy()


source["name_norm"] = (
    source["playerName"]
    .apply(normalize_name)
)


# ============================================================
# REMOVE DUPLICATES
# ============================================================

source = source.drop_duplicates(
    subset=[
        "name_norm",
        "season_year",
        "source_position"
    ],
    keep="first"
).reset_index(drop=True)


print("=" * 70)
print("CROSS-POSITION EXACT MATCH CHECK")
print("=" * 70)

print(
    "Unique source rows:",
    len(source)
)


# ============================================================
# BUILD LOOKUP
# ============================================================

source_groups = (
    source
    .groupby(
        [
            "name_norm",
            "season_year"
        ]
    )
)


recoverable = []
ambiguous = []


# ============================================================
# CHECK UNMATCHED POSITION-AWARE ROWS
# ============================================================

for ml_idx, row in ml.iterrows():

    # We only care about outfield players
    if pd.isna(row["source_position"]):
        continue

    key = (
        row["name_norm"],
        row["season_str"]
    )

    if key not in source_groups.groups:
        continue

    indices = source_groups.groups[key]

    candidates = source.loc[
        indices
    ]

    # --------------------------------------------------------
    # ONE UNIQUE SOURCE PLAYER-SEASON
    # --------------------------------------------------------

    if len(candidates) == 1:

        source_row = candidates.iloc[0]

        if (
            source_row["source_position"]
            != row["source_position"]
        ):

            recoverable.append({
                "ml_index": ml_idx,
                "season": row["season_str"],
                "player": row["player_name"],
                "ml_position": row["source_position"],
                "source_position":
                    source_row["source_position"],
                "source_name":
                    source_row["playerName"]
            })

    # --------------------------------------------------------
    # MULTIPLE DIFFERENT POSITIONS
    # --------------------------------------------------------

    else:

        positions = sorted(
            candidates[
                "source_position"
            ].unique()
        )

        if len(positions) > 1:

            ambiguous.append({
                "season": row["season_str"],
                "player": row["player_name"],
                "ml_position": row["source_position"],
                "source_positions": positions
            })


# ============================================================
# RESULTS
# ============================================================

print(
    "\nUnique cross-position matches:",
    len(recoverable)
)

print(
    "Actually ambiguous matches:",
    len(ambiguous)
)


# ============================================================
# UNIQUE CROSS-POSITION MATCHES
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "UNIQUE CROSS-POSITION MATCHES"
)

print(
    "=" * 70
)


for item in recoverable:

    print(
        f"{item['season']} | "
        f"{item['player']} | "
        f"ML: {item['ml_position']} | "
        f"Source: {item['source_position']} | "
        f"Source name: {item['source_name']}"
    )


# ============================================================
# ACTUALLY AMBIGUOUS
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "ACTUALLY AMBIGUOUS"
)

print(
    "=" * 70
)


for item in ambiguous:

    print(
        f"{item['season']} | "
        f"{item['player']} | "
        f"ML: {item['ml_position']} | "
        f"Source positions: "
        f"{item['source_positions']}"
    )