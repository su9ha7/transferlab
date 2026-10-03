import pandas as pd
import numpy as np
import re
import unicodedata
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

ML_FILE = ROOT / "data" / "processed" / "ml_ready_dataset_enriched.csv"

SOURCE_DIR = (
    ROOT
    / "data" / "raw"
    / "pl_archive"
    / "Premier-League-Stats-main"
    / "pl_stats"
    / "players"
    / "by_position"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed"
    / "ml_ready_dataset_position_enriched.csv"
)


# ============================================================
# NAME NORMALIZATION
# ============================================================

def normalize_name(name):

    if pd.isna(name):
        return ""

    name = unicodedata.normalize("NFKD", str(name))

    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    name = name.lower()

    name = re.sub(r"[^a-z0-9]+", " ", name)

    return re.sub(r"\s+", " ", name).strip()


# ============================================================
# LOAD ML DATA
# ============================================================

print("=" * 60)
print("LOADING ML DATASET")
print("=" * 60)

ml = pd.read_csv(ML_FILE)

print("ML shape:", ml.shape)

ml["season_str"] = (
    ml["season"]
    .astype(str)
    .str.extract(r"(\d{4})")[0]
)

ml["name_norm"] = ml["player_name"].apply(
    normalize_name
)


# ============================================================
# POSITION MAPPING
# ============================================================

def map_position(position):

    position = str(position).strip().lower()

    if position == "defender":
        return "Defender"

    if position == "midfield":
        return "Midfielder"

    if position == "attack":
        return "Forward"

    return None


ml["source_position"] = ml["position"].apply(
    map_position
)


# ============================================================
# LOAD SOURCE
# ============================================================

print("\n" + "=" * 60)
print("LOADING PL STATS SOURCE")
print("=" * 60)

folders = [
    ("Defender", "Defender"),
    ("Midfielder", "Midfielder"),
    ("Forward", "Forward"),
]

frames = []

for folder, position in folders:

    files = sorted(
        (SOURCE_DIR / folder).glob("*.csv")
    )

    print(f"{folder}: {len(files)} files")

    for file in files:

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

print("\nCombined source shape:", source.shape)


# ============================================================
# FILTER SEASONS
# ============================================================

source = source[
    source["season_year"].isin(
        ["2020", "2021", "2022", "2023", "2024"]
    )
].copy()

print(
    "Source after season filter:",
    source.shape
)


# ============================================================
# NORMALIZE SOURCE NAMES
# ============================================================

source["name_norm"] = source["playerName"].apply(
    normalize_name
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

print(
    "Unique source rows:",
    len(source)
)


# ============================================================
# BUILD LOOKUPS
# ============================================================

position_lookup = {}

for idx, row in source.iterrows():

    key = (
        row["name_norm"],
        row["season_year"],
        row["source_position"]
    )

    position_lookup[key] = idx


name_season_lookup = {}

for idx, row in source.iterrows():

    key = (
        row["name_norm"],
        row["season_year"]
    )

    name_season_lookup.setdefault(
        key,
        []
    ).append(idx)


# ============================================================
# EXACT SAME-POSITION MATCHES
# ============================================================

print("\n" + "=" * 60)
print("MATCHING")
print("=" * 60)

exact_matches = {}

for ml_idx, row in ml.iterrows():

    key = (
        row["name_norm"],
        row["season_str"],
        row["source_position"]
    )

    if key in position_lookup:

        exact_matches[ml_idx] = position_lookup[key]


print(
    "Exact same-position matches:",
    len(exact_matches)
)


# ============================================================
# VERIFIED NAME ALIASES
# ============================================================

# All names are already normalized here.

aliases = {

    # Jóhann Berg Gudmundsson
    ("johann berg gudmundsson", "2020", "Forward"):
        "johann gudmundsson",

    # Andrew Robertson
    ("andrew robertson", "2020", "Defender"):
        "andy robertson",
    ("andrew robertson", "2021", "Defender"):
        "andy robertson",
    ("andrew robertson", "2022", "Defender"):
        "andy robertson",
    ("andrew robertson", "2023", "Defender"):
        "andy robertson",
    ("andrew robertson", "2024", "Defender"):
        "andy robertson",

    # Konstantinos Tsimikas
    ("konstantinos tsimikas", "2020", "Defender"):
        "kostas tsimikas",
    ("konstantinos tsimikas", "2021", "Defender"):
        "kostas tsimikas",
    ("konstantinos tsimikas", "2022", "Defender"):
        "kostas tsimikas",
    ("konstantinos tsimikas", "2023", "Defender"):
        "kostas tsimikas",

    # Ferdi Kadıoğlu
    ("ferdi kadioglu", "2024", "Defender"):
        "ferdi kadioglu",

    # Vitaliy Mykolenko
    ("vitaliy mykolenko", "2021", "Defender"):
        "vitalii mykolenko",
    ("vitaliy mykolenko", "2022", "Defender"):
        "vitalii mykolenko",
    ("vitaliy mykolenko", "2023", "Defender"):
        "vitalii mykolenko",
    ("vitaliy mykolenko", "2024", "Defender"):
        "vitalii mykolenko",

    # Ben Brereton Díaz
    ("ben brereton diaz", "2023", "Forward"):
        "ben brereton",

    # Ilya Zabarnyi
    ("ilya zabarnyi", "2022", "Defender"):
        "illia zabarnyi",
    ("ilya zabarnyi", "2023", "Defender"):
        "illia zabarnyi",

    # Tom Cannon
    ("tom cannon", "2022", "Forward"):
        "thomas cannon",

    # Yegor Yarmolyuk
    ("yegor yarmolyuk", "2023", "Midfielder"):
        "yehor yarmoliuk",
    ("yegor yarmolyuk", "2024", "Midfielder"):
        "yehor yarmoliuk",

    # Carlos Alcaraz
    ("carlos alcaraz", "2024", "Midfielder"):
        "charly alcaraz",

    # Oliver Scarles
    ("oliver scarles", "2024", "Defender"):
        "ollie scarles",
}


# ============================================================
# ALIAS MATCHES
# ============================================================

alias_matches = {}

for ml_idx, row in ml.iterrows():

    if ml_idx in exact_matches:
        continue

    key = (
        row["name_norm"],
        row["season_str"],
        row["source_position"]
    )

    if key not in aliases:
        continue

    source_name = aliases[key]

    candidates = source[
        (source["name_norm"] == source_name)
        &
        (source["season_year"] == row["season_str"])
        &
        (
            source["source_position"]
            == row["source_position"]
        )
    ]

    if len(candidates) == 1:

        alias_matches[ml_idx] = candidates.index[0]


print(
    "Verified alias matches:",
    len(alias_matches)
)


# ============================================================
# CROSS-POSITION UNIQUE MATCHES
# ============================================================

cross_position_matches = {}

for ml_idx, row in ml.iterrows():

    if ml_idx in exact_matches:
        continue

    if ml_idx in alias_matches:
        continue

    if pd.isna(row["source_position"]):
        continue

    key = (
        row["name_norm"],
        row["season_str"]
    )

    candidates = name_season_lookup.get(
        key,
        []
    )

    # Exactly one source player-season.
    # Position may differ between datasets.
    if len(candidates) == 1:

        cross_position_matches[ml_idx] = (
            candidates[0]
        )


print(
    "Unique cross-position matches:",
    len(cross_position_matches)
)


# ============================================================
# COMBINE ALL SAFE MATCHES
# ============================================================

safe_matches = {}

safe_matches.update(exact_matches)
safe_matches.update(alias_matches)
safe_matches.update(cross_position_matches)


print(
    "Total safe outfield matches:",
    len(safe_matches)
)


# ============================================================
# NUMERIC FEATURES ONLY
# ============================================================

exclude_columns = {
    "playerName",
    "playerId",
    "position",
    "team_name",
    "team_id",
    "nationality",
    "season",
    "season_year",
    "source_position",
    "name_norm",
}

candidate_columns = [
    col
    for col in source.columns
    if col not in exclude_columns
]

numeric_columns = [
    col
    for col in candidate_columns
    if pd.api.types.is_numeric_dtype(
        source[col]
    )
]

print(
    "\nNumeric PL Stats features:",
    len(numeric_columns)
)


# ============================================================
# PREFIX FEATURES
# ============================================================

feature_data = (
    source[numeric_columns]
    .rename(
        columns={
            col: f"pl_{col}"
            for col in numeric_columns
        }
    )
)


# ============================================================
# CREATE FEATURE BLOCK
# ============================================================

feature_block = pd.DataFrame(
    np.nan,
    index=ml.index,
    columns=feature_data.columns,
    dtype=float
)


# ============================================================
# FILL FEATURES
# ============================================================

for ml_idx, source_idx in safe_matches.items():

    feature_block.loc[ml_idx] = (
        feature_data.loc[source_idx].to_numpy()
    )


# ============================================================
# MERGE
# ============================================================

ml = pd.concat(
    [
        ml,
        feature_block
    ],
    axis=1
)


# ============================================================
# REMOVE TEMPORARY COLUMNS
# ============================================================

ml.drop(
    columns=[
        "season_str",
        "name_norm",
        "source_position"
    ],
    inplace=True,
    errors="ignore"
)


# ============================================================
# SAVE
# ============================================================

ml.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("POSITION ENRICHMENT COMPLETE")
print("=" * 60)

print(
    "Final shape:",
    ml.shape
)

print(
    "Same-position matches:",
    len(exact_matches)
)

print(
    "Alias matches:",
    len(alias_matches)
)

print(
    "Cross-position matches:",
    len(cross_position_matches)
)

print(
    "Total safe outfield matches:",
    len(safe_matches)
)


# ============================================================
# COVERAGE
# ============================================================

outfield_mask = (
    ~ml["position"]
    .astype(str)
    .str.lower()
    .eq("goalkeeper")
)

outfield_total = outfield_mask.sum()

print(
    "Total outfield rows:",
    outfield_total
)

print(
    "Unmatched outfield rows:",
    outfield_total - len(safe_matches)
)


# ============================================================
# POSITION COVERAGE
# ============================================================

print("\n" + "=" * 60)
print("COVERAGE BY POSITION")
print("=" * 60)

new_columns = [
    col
    for col in ml.columns
    if col.startswith("pl_")
]


for position in [
    "Attack",
    "Midfield",
    "Defender"
]:

    mask = (
        ml["position"]
        .astype(str)
        .str.lower()
        .eq(position.lower())
    )

    total = mask.sum()

    enriched = (
        ml.loc[
            mask,
            new_columns
        ]
        .notna()
        .any(axis=1)
        .sum()
    )

    print(
        f"{position}: "
        f"{enriched}/{total} enriched"
    )


print(
    "\nPL Stats columns added:",
    len(new_columns)
)

print(
    "\nSaved to:"
)

print(
    OUTPUT_FILE
)