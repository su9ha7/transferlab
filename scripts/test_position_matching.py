import pandas as pd
import re
import unicodedata
from rapidfuzz import process, fuzz
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ==================================================
# 1. LOAD ML DATASET
# ==================================================

ml = pd.read_csv(
    f"{_REPO_ROOT}/data/processed/ml_ready_dataset_enriched.csv"
)


# ==================================================
# 2. NAME NORMALIZATION
# ==================================================

def normalize_name(name):

    if pd.isna(name):
        return ""

    name = str(name)

    name = unicodedata.normalize(
        "NFKD",
        name
    )

    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    name = name.lower()

    name = re.sub(
        r"[^a-z0-9]",
        "",
        name
    )

    return name


ml["name_norm"] = ml["player_name"].apply(
    normalize_name
)


# ==================================================
# 3. SEASON CONVERSION
# ==================================================

ml["source_season"] = (
    ml["season"].astype(str)
    + "-"
    + (ml["season"] + 1).astype(str).str[-2:]
)


# ==================================================
# 4. LOAD SOURCE DATA
# ==================================================

base = (
    f"{_REPO_ROOT}/data/raw/pl_archive/Premier-League-Stats-main"
    "/pl_stats/players/by_position"
)

positions = [
    "Midfielder",
    "Forward",
    "Defender"
]

seasons = [
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25"
]

source_data = []


for position in positions:

    for season in seasons:

        path = (
            f"{base}\\{position}\\"
            f"{season}_{position}_players_stats.csv"
        )

        df = pd.read_csv(path)

        temp = df[
            [
                "playerId",
                "playerName",
                "position",
                "season"
            ]
        ].copy()

        temp["name_norm"] = temp[
            "playerName"
        ].apply(normalize_name)

        source_data.append(temp)


source = pd.concat(
    source_data,
    ignore_index=True
)


# ==================================================
# 5. REMOVE DUPLICATE SOURCE IDENTITIES
# ==================================================

source = source.drop_duplicates(
    subset=[
        "name_norm",
        "season"
    ]
)


# ==================================================
# 6. POSITION MAPPING
# ==================================================

position_map = {
    "Attack": "Forward",
    "Midfield": "Midfielder",
    "Defender": "Defender"
}


# ==================================================
# 7. EXACT MATCH CHECK
# ==================================================

exact_keys = set(
    zip(
        source["name_norm"],
        source["season"]
    )
)


ml["exact_match"] = [
    (
        name,
        season
    ) in exact_keys
    for name, season in zip(
        ml["name_norm"],
        ml["source_season"]
    )
]


# ==================================================
# 8. SAFE FUZZY MATCHES
# ==================================================

fuzzy_results = []


unmatched = ml[
    ~ml["exact_match"]
    &
    (ml["position"] != "Goalkeeper")
].copy()


for idx, row in unmatched.iterrows():

    source_position = position_map.get(
        row["position"]
    )

    candidates = source[
        (source["season"] == row["source_season"])
        &
        (source["position"] == source_position)
    ]

    choices = (
        candidates["name_norm"]
        .drop_duplicates()
        .tolist()
    )

    if not choices:
        continue

    results = process.extract(
        row["name_norm"],
        choices,
        scorer=fuzz.ratio,
        limit=2
    )

    if not results:
        continue

    best_name, best_score, _ = results[0]

    second_score = (
        results[1][1]
        if len(results) > 1
        else 0
    )

    # Conservative threshold
    if (
        best_score >= 82
        and
        (best_score - second_score) >= 8
    ):

        match = candidates[
            candidates["name_norm"] == best_name
        ]

        if len(match) == 1:

            r = match.iloc[0]

            fuzzy_results.append({
                "ml_index": idx,
                "player_name": row["player_name"],
                "season": row["season"],
                "source_name": r["playerName"],
                "score": best_score
            })


# ==================================================
# 9. FINAL COVERAGE
# ==================================================

fuzzy_indices = {
    x["ml_index"]
    for x in fuzzy_results
}


ml["safe_match"] = (
    ml["exact_match"]
    |
    ml.index.isin(fuzzy_indices)
)


# ==================================================
# 10. SUMMARY
# ==================================================

print("\n==============================")
print("FINAL MATCH COVERAGE")
print("==============================")

print(
    "Total ML rows:",
    len(ml)
)

print(
    "Exact matches:",
    ml["exact_match"].sum()
)

print(
    "Safe fuzzy matches:",
    len(fuzzy_results)
)

print(
    "Total safe outfield matches:",
    ml["safe_match"].sum()
)

print(
    "Unmatched outfield:",
    (
        (~ml["safe_match"])
        &
        (ml["position"] != "Goalkeeper")
    ).sum()
)

print(
    "Goalkeeper rows:",
    (
        ml["position"] == "Goalkeeper"
    ).sum()
)


# ==================================================
# 11. SHOW FUZZY MATCHES
# ==================================================

print("\n==============================")
print("SAFE FUZZY MATCHES")
print("==============================")

if fuzzy_results:

    print(
        pd.DataFrame(
            fuzzy_results
        ).to_string(index=False)
    )

else:

    print("None")


# ==================================================
# 12. SHOW REMAINING OUTFIELD MISSES
# ==================================================

remaining = ml[
    (~ml["safe_match"])
    &
    (ml["position"] != "Goalkeeper")
][
    [
        "player_name",
        "position",
        "season"
    ]
].drop_duplicates()


print("\n==============================")
print("REMAINING OUTFIELD MISSES")
print("==============================")

print(
    remaining.to_string(index=False)
)