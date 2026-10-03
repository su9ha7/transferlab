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


# ------------------------------------------------------------
# LOAD ML DATA
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# LOAD SOURCE
# ------------------------------------------------------------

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

source = source[
    source["season_year"].isin(
        ["2020", "2021", "2022", "2023", "2024"]
    )
].copy()

source["name_norm"] = (
    source["playerName"]
    .apply(normalize_name)
)


# ------------------------------------------------------------
# BUILD SOURCE LOOKUP
# ------------------------------------------------------------

source_keys = set(
    zip(
        source["name_norm"],
        source["season_year"],
        source["source_position"]
    )
)


# ------------------------------------------------------------
# FIND MISMATCHED OUTFIELD ROWS
# ------------------------------------------------------------

mismatch = ml[
    ml["source_position"].notna()
    &
    ~ml.apply(
        lambda row:
        (
            row["name_norm"],
            row["season_str"],
            row["source_position"]
        ) in source_keys,
        axis=1
    )
].copy()


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

print("=" * 70)
print("POSITION-AWARE UNMATCHED OUTFIELD PLAYERS")
print("=" * 70)

print(
    "Total unmatched:",
    len(mismatch)
)

print()

for position in [
    "Forward",
    "Midfielder",
    "Defender"
]:

    subset = mismatch[
        mismatch["source_position"] == position
    ]

    print(
        f"\n{position}: {len(subset)}"
    )

    for _, row in subset.sort_values(
        ["season_str", "player_name"]
    ).iterrows():

        print(
            f"{row['season_str']} | "
            f"{row['player_name']}"
        )