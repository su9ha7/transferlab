import pandas as pd
import re
import unicodedata
from rapidfuzz.fuzz import ratio


SOFASCORE_FILE = "data/processed/sofascore_gk_season_stats.csv"
TRANSFERMARKT_FILE = "data/processed/player_info.csv"

OUTPUT_FILE = "data/processed/sofascore_transfermarkt_gk_mapping.csv"


def normalize_name(name):
    if pd.isna(name):
        return ""

    name = str(name).lower()

    # Remove accents
    name = unicodedata.normalize("NFKD", name)
    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    # Keep letters/numbers only
    name = re.sub(r"[^a-z0-9]", "", name)

    return name


sofa = pd.read_csv(SOFASCORE_FILE)
tm = pd.read_csv(TRANSFERMARKT_FILE)

# Normalize names
sofa["name_norm"] = sofa["player_name"].apply(normalize_name)
tm["name_norm"] = tm["player_name"].apply(normalize_name)

# Build exact normalized-name lookup
tm_lookup = {}

for _, row in tm.iterrows():
    name = row["name_norm"]

    if name not in tm_lookup:
        tm_lookup[name] = []

    tm_lookup[name].append(row)


mapping_rows = []

for _, sofa_row in sofa.iterrows():

    sofa_name = sofa_row["player_name"]
    sofa_norm = sofa_row["name_norm"]

    candidates = tm_lookup.get(sofa_norm, [])

    if len(candidates) == 1:

        candidate = candidates[0]

        mapping_rows.append({
            "sofascore_player_id": sofa_row["player_id"],
            "sofascore_name": sofa_name,
            "season": sofa_row["season"],
            "sofascore_team": sofa_row["team"],
            "transfermarkt_player_id": candidate["player_id"],
            "transfermarkt_name": candidate["player_name"],
            "match_status": "NAME_EXACT",
            "match_score": 100,
        })

    elif len(candidates) > 1:

        for candidate in candidates:

            mapping_rows.append({
                "sofascore_player_id": sofa_row["player_id"],
                "sofascore_name": sofa_name,
                "season": sofa_row["season"],
                "sofascore_team": sofa_row["team"],
                "transfermarkt_player_id": candidate["player_id"],
                "transfermarkt_name": candidate["player_name"],
                "match_status": "AMBIGUOUS",
                "match_score": 100,
            })

    else:

        # Find possible fuzzy candidates, but DO NOT confirm them.
        scores = []

        for _, candidate in tm.iterrows():

            score = ratio(
                sofa_norm,
                candidate["name_norm"]
            )

            if score >= 90:
                scores.append(
                    (
                        score,
                        candidate
                    )
                )

        scores.sort(
            key=lambda x: x[0],
            reverse=True
        )

        if scores:

            for score, candidate in scores[:3]:

                mapping_rows.append({
                    "sofascore_player_id": sofa_row["player_id"],
                    "sofascore_name": sofa_name,
                    "season": sofa_row["season"],
                    "sofascore_team": sofa_row["team"],
                    "transfermarkt_player_id": candidate["player_id"],
                    "transfermarkt_name": candidate["player_name"],
                    "match_status": "FUZZY_REVIEW",
                    "match_score": round(score, 1),
                })

        else:

            mapping_rows.append({
                "sofascore_player_id": sofa_row["player_id"],
                "sofascore_name": sofa_name,
                "season": sofa_row["season"],
                "sofascore_team": sofa_row["team"],
                "transfermarkt_player_id": None,
                "transfermarkt_name": None,
                "match_status": "UNMATCHED",
                "match_score": None,
            })


mapping = pd.DataFrame(mapping_rows)

mapping.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n===================================")
print("MAPPING CREATED")
print("===================================")

print("Rows:", len(mapping))

print("\nStatus counts:")
print(mapping["match_status"].value_counts())

print("\nSaved:")
print(OUTPUT_FILE)