import duckdb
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

PROJECT_ROOT = Path(
    f"{_REPO_ROOT}"
)

DUCKDB_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "transfermarket"
    / "transfermarkt-datasets.duckdb"
)

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transfer_history_features_2020_2024.csv"
)

AUDIT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transfer_player_mapping_audit.csv"
)

UNMATCHED_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transfer_unmatched_players.csv"
)


SEASONS = [2020, 2021, 2022, 2023, 2024]


# ============================================================
# NAME NORMALIZATION
# ============================================================

def normalize_name(name):

    if pd.isna(name):
        return ""

    name = str(name).strip().lower()

    name = unicodedata.normalize(
        "NFKD",
        name
    )

    name = "".join(
        c
        for c in name
        if not unicodedata.combining(c)
    )

    name = re.sub(
        r"[^a-z0-9]+",
        " ",
        name
    )

    name = re.sub(
        r"\s+",
        " ",
        name
    ).strip()

    return name


# ============================================================
# SEASON WINDOWS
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
# LOAD DUCKDB
# ============================================================

print("=" * 70)
print("LOADING TRANSFERMARKT DATABASE")
print("=" * 70)

con = duckdb.connect(
    str(DUCKDB_PATH),
    read_only=True
)

players = con.execute(
    """
    SELECT
        player_id,
        name,
        date_of_birth
    FROM players
    """
).fetchdf()

transfers = con.execute(
    """
    SELECT
        player_id,
        transfer_date,
        transfer_season,
        from_club_id,
        to_club_id,
        from_club_name,
        to_club_name,
        transfer_fee,
        market_value_in_eur,
        player_name
    FROM transfers
    """
).fetchdf()

valuations = con.execute(
    """
    SELECT
        player_id,
        date,
        market_value_in_eur,
        current_club_name,
        current_club_id,
        player_club_domestic_competition_id
    FROM player_valuations
    """
).fetchdf()

con.close()

print(
    f"Players:       {len(players):,}"
)

print(
    f"Transfers:     {len(transfers):,}"
)

print(
    f"Valuations:    {len(valuations):,}"
)


# ============================================================
# LOAD OUR DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING OUR ML DATASET")
print("=" * 70)

ml = pd.read_csv(
    INPUT_PATH
)

ml["season"] = pd.to_numeric(
    ml["season"],
    errors="coerce"
).astype("Int64")

ml = ml[
    ml["season"].isin(SEASONS)
].copy()

print(
    f"Rows:           {len(ml):,}"
)

print(
    f"Unique players: {ml['player_name'].nunique():,}"
)


# ============================================================
# CLEAN DATES / NUMERIC VALUES
# ============================================================

players["date_of_birth"] = pd.to_datetime(
    players["date_of_birth"],
    errors="coerce"
)

valuations["date"] = pd.to_datetime(
    valuations["date"],
    errors="coerce"
)

transfers["transfer_date"] = pd.to_datetime(
    transfers["transfer_date"],
    errors="coerce"
)

valuations["market_value_in_eur"] = pd.to_numeric(
    valuations["market_value_in_eur"],
    errors="coerce"
)

transfers["transfer_fee"] = pd.to_numeric(
    transfers["transfer_fee"],
    errors="coerce"
)

transfers["market_value_in_eur"] = pd.to_numeric(
    transfers["market_value_in_eur"],
    errors="coerce"
)


# ============================================================
# NORMALIZED NAMES
# ============================================================

ml["name_norm"] = ml[
    "player_name"
].apply(normalize_name)

players["name_norm"] = players[
    "name"
].apply(normalize_name)


# ============================================================
# PREPARE VALUATION HISTORY
# ============================================================

print("\n" + "=" * 70)
print("PREPARING VALUATION HISTORY")
print("=" * 70)

needed_names = set(
    ml["name_norm"]
)

players_candidates = players[
    players["name_norm"].isin(
        needed_names
    )
].copy()

print(
    f"Candidate Transfermarkt players: "
    f"{len(players_candidates):,}"
)


# ============================================================
# CREATE SEASONAL VALUATION SNAPSHOTS
# ============================================================

seasonal_valuations = []

for season in SEASONS:

    start = season_start(season)
    end = season_end(season)

    temp = valuations[
        (valuations["date"] >= start)
        &
        (valuations["date"] <= end)
    ].copy()

    temp["season"] = season

    # Last valuation in that season
    temp = (
        temp
        .sort_values(
            ["player_id", "date"]
        )
        .groupby(
            ["player_id", "season"],
            as_index=False
        )
        .tail(1)
    )

    seasonal_valuations.append(
        temp
    )

seasonal_valuations = pd.concat(
    seasonal_valuations,
    ignore_index=True
)

print(
    f"Seasonal valuation snapshots: "
    f"{len(seasonal_valuations):,}"
)


# ============================================================
# BUILD PLAYER-SEASON CANDIDATE MATCHES
# ============================================================

print("\n" + "=" * 70)
print("RESOLVING PLAYER IDENTITIES")
print("=" * 70)


audit_rows = []

for _, row in ml.iterrows():

    player_name = row["player_name"]
    season = int(row["season"])
    name_norm = row["name_norm"]

    our_age = pd.to_numeric(
        row.get("age"),
        errors="coerce"
    )

    our_mv = pd.to_numeric(
        row.get(
            "current_market_value_eur"
        ),
        errors="coerce"
    )

    # --------------------------------------------------------
    # Candidates with same normalized name
    # --------------------------------------------------------

    candidates = players_candidates[
        players_candidates["name_norm"]
        == name_norm
    ].copy()

    if len(candidates) == 0:

        audit_rows.append({
            "player_name": player_name,
            "season": season,
            "chosen_player_id": np.nan,
            "chosen_transfermarkt_name": np.nan,
            "candidate_count": 0,
            "confidence": "UNMATCHED",
            "age_difference": np.nan,
            "market_value_difference_pct": np.nan,
            "valuation_exists": 0,
            "reason": "No name match"
        })

        continue


    # --------------------------------------------------------
    # Candidate scoring
    # --------------------------------------------------------

    scored = []

    for _, candidate in candidates.iterrows():

        player_id = int(
            candidate["player_id"]
        )

        dob = candidate[
            "date_of_birth"
        ]

        # --------------------------------------------
        # Age at end of season
        # --------------------------------------------

        if pd.notna(dob):

            season_end_date = season_end(
                season
            )

            age_years = (
                season_end_date - dob
            ).days / 365.25

        else:

            age_years = np.nan


        # --------------------------------------------
        # Age difference
        # --------------------------------------------

        if (
            pd.notna(our_age)
            and pd.notna(age_years)
        ):

            age_diff = abs(
                our_age - age_years
            )

        else:

            age_diff = np.nan


        # --------------------------------------------
        # Seasonal valuation
        # --------------------------------------------

        candidate_values = seasonal_valuations[
            (
                seasonal_valuations[
                    "player_id"
                ]
                == player_id
            )
            &
            (
                seasonal_valuations[
                    "season"
                ]
                == season
            )
        ]

        valuation_exists = (
            len(candidate_values) > 0
        )

        if valuation_exists:

            # Last seasonal value
            candidate_mv = candidate_values.iloc[
                -1
            ][
                "market_value_in_eur"
            ]

        else:

            candidate_mv = np.nan


        # --------------------------------------------
        # Market-value difference
        # --------------------------------------------

        if (
            pd.notna(our_mv)
            and pd.notna(candidate_mv)
            and our_mv > 0
            and candidate_mv > 0
        ):

            mv_diff_pct = abs(
                np.log(
                    candidate_mv / our_mv
                )
            )

        else:

            mv_diff_pct = np.nan


        # --------------------------------------------
        # Score
        # --------------------------------------------

        score = 0.0

        # Historical valuation existence
        if valuation_exists:
            score += 5.0

        # Age match
        if pd.notna(age_diff):

            if age_diff <= 0.25:
                score += 5.0

            elif age_diff <= 0.75:
                score += 3.0

            elif age_diff <= 1.5:
                score += 1.0

        # Market value match
        if pd.notna(mv_diff_pct):

            if mv_diff_pct <= 0.10:
                score += 7.0

            elif mv_diff_pct <= 0.25:
                score += 5.0

            elif mv_diff_pct <= 0.50:
                score += 3.0

            elif mv_diff_pct <= 1.00:
                score += 1.0


        scored.append({
            "player_id": player_id,
            "name": candidate["name"],
            "score": score,
            "age_difference": age_diff,
            "market_value_difference_pct": mv_diff_pct,
            "valuation_exists": int(
                valuation_exists
            )
        })


    scored_df = pd.DataFrame(
        scored
    )

    scored_df = scored_df.sort_values(
        [
            "score",
            "valuation_exists"
        ],
        ascending=False
    ).reset_index(
        drop=True
    )


    # --------------------------------------------------------
    # Pick candidate
    # --------------------------------------------------------

    best = scored_df.iloc[0]

    if len(scored_df) > 1:

        second = scored_df.iloc[1]

        score_gap = (
            best["score"]
            - second["score"]
        )

    else:

        score_gap = best["score"]


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    if best["score"] >= 15 and score_gap >= 3:

        confidence = "HIGH"

    elif best["score"] >= 10 and score_gap >= 2:

        confidence = "MEDIUM"

    else:

        confidence = "LOW"


    # --------------------------------------------------------
    # Reason
    # --------------------------------------------------------

    reasons = []

    if best["valuation_exists"]:
        reasons.append(
            "seasonal valuation"
        )

    if (
        pd.notna(best["age_difference"])
        and best["age_difference"] <= 0.75
    ):
        reasons.append(
            "age match"
        )

    if (
        pd.notna(
            best[
                "market_value_difference_pct"
            ]
        )
        and best[
            "market_value_difference_pct"
        ] <= 0.25
    ):
        reasons.append(
            "market value match"
        )

    reason = " + ".join(
        reasons
    )

    if reason == "":
        reason = "weak evidence"


    audit_rows.append({
        "player_name": player_name,
        "season": season,
        "chosen_player_id": int(
            best["player_id"]
        ),
        "chosen_transfermarkt_name": best[
            "name"
        ],
        "candidate_count": len(
            scored_df
        ),
        "confidence": confidence,
        "age_difference": best[
            "age_difference"
        ],
        "market_value_difference_pct": best[
            "market_value_difference_pct"
        ],
        "valuation_exists": best[
            "valuation_exists"
        ],
        "score": best["score"],
        "score_gap": score_gap,
        "reason": reason
    })


# ============================================================
# AUDIT DATAFRAME
# ============================================================

audit = pd.DataFrame(
    audit_rows
)

audit.to_csv(
    AUDIT_PATH,
    index=False
)


print(
    f"\nMapping audit saved:\n{AUDIT_PATH}"
)


# ============================================================
# AUDIT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MAPPING AUDIT SUMMARY")
print("=" * 70)

print(
    audit[
        "confidence"
    ]
    .value_counts()
    .to_string()
)

print(
    "\nAverage candidates per row:",
    round(
        audit[
            "candidate_count"
        ].mean(),
        2
    )
)


# ============================================================
# SHOW LOW-CONFIDENCE CASES
# ============================================================

low_conf = audit[
    audit["confidence"]
    == "LOW"
].copy()

print(
    f"\nLOW confidence rows: "
    f"{len(low_conf)}"
)

if len(low_conf) > 0:

    print(
        low_conf[
            [
                "player_name",
                "season",
                "chosen_transfermarkt_name",
                "candidate_count",
                "age_difference",
                "market_value_difference_pct",
                "score",
                "score_gap",
                "reason"
            ]
        ]
        .head(50)
        .to_string(index=False)
    )


# ============================================================
# MERGE VERIFIED IDs
# ============================================================

ml = ml.merge(
    audit[
        [
            "player_name",
            "season",
            "chosen_player_id",
            "confidence"
        ]
    ],
    on=[
        "player_name",
        "season"
    ],
    how="left"
)

ml = ml.rename(
    columns={
        "chosen_player_id":
            "transfermarkt_player_id"
    }
)


# ============================================================
# PREPARE TRANSFERS
# ============================================================

needed_ids = set(
    ml[
        "transfermarkt_player_id"
    ]
    .dropna()
    .astype(int)
)

transfers_needed = transfers[
    transfers["player_id"].isin(
        needed_ids
    )
].copy()

transfers_needed = transfers_needed[
    transfers_needed["transfer_date"].notna()
].copy()

transfers_needed = transfers_needed.sort_values(
    [
        "player_id",
        "transfer_date"
    ]
)


# ============================================================
# BUILD TRANSFER FEATURES
# ============================================================

print("\n" + "=" * 70)
print("BUILDING TRANSFER-HISTORY FEATURES")
print("=" * 70)


results = []


for _, row in ml.iterrows():

    player_id = row[
        "transfermarkt_player_id"
    ]

    season = int(
        row["season"]
    )

    confidence = row[
        "confidence"
    ]

    # --------------------------------------------------------
    # Cutoff
    # --------------------------------------------------------

    seasonal_value = seasonal_valuations[
        (
            seasonal_valuations[
                "player_id"
            ]
            == player_id
        )
        &
        (
            seasonal_valuations[
                "season"
            ]
            == season
        )
    ]

    if len(seasonal_value) > 0:

        cutoff = seasonal_value.iloc[
            -1
        ]["date"]

    else:

        cutoff = pd.NaT


    record = {

        "player_name":
            row["player_name"],

        "season":
            season,

        "transfermarkt_player_id":
            player_id,

        "mapping_confidence":
            confidence,

        "valuation_cutoff_date":
            cutoff,

        "previous_transfer_fee":
            np.nan,

        "previous_transfer_market_value":
            np.nan,

        "years_since_previous_transfer":
            np.nan,

        "number_of_previous_transfers":
            0,

        "previous_transfer_was_free":
            np.nan,

        "previous_transfer_fee_to_mv":
            np.nan,

        "previous_transfer_date":
            pd.NaT,

        "previous_transfer_from_club":
            np.nan,

        "previous_transfer_to_club":
            np.nan
    }


    if (
        pd.isna(player_id)
        or pd.isna(cutoff)
    ):

        results.append(
            record
        )

        continue


    # --------------------------------------------------------
    # Player transfer history
    # --------------------------------------------------------

    player_transfers = transfers_needed[
        transfers_needed[
            "player_id"
        ]
        == int(player_id)
    ].copy()


    if len(player_transfers) == 0:

        results.append(
            record
        )

        continue


    # --------------------------------------------------------
    # Historical transfers only
    # --------------------------------------------------------

    historical = player_transfers[
        player_transfers[
            "transfer_date"
        ]
        <= cutoff
    ].copy()


    if len(historical) == 0:

        results.append(
            record
        )

        continue


    historical = historical.sort_values(
        "transfer_date"
    )


    # --------------------------------------------------------
    # Count previous transfers
    # --------------------------------------------------------

    record[
        "number_of_previous_transfers"
    ] = len(
        historical
    )


    # --------------------------------------------------------
    # Most recent previous transfer
    # --------------------------------------------------------

    previous = historical.iloc[
        -1
    ]

    transfer_date = previous[
        "transfer_date"
    ]

    record[
        "previous_transfer_date"
    ] = transfer_date

    record[
        "previous_transfer_fee"
    ] = previous[
        "transfer_fee"
    ]

    record[
        "previous_transfer_market_value"
    ] = previous[
        "market_value_in_eur"
    ]

    record[
        "previous_transfer_from_club"
    ] = previous[
        "from_club_name"
    ]

    record[
        "previous_transfer_to_club"
    ] = previous[
        "to_club_name"
    ]


    # --------------------------------------------------------
    # Years since previous transfer
    # --------------------------------------------------------

    days_since = (
        cutoff - transfer_date
    ).days

    record[
        "years_since_previous_transfer"
    ] = days_since / 365.25


    # --------------------------------------------------------
    # Free transfer
    # --------------------------------------------------------

    fee = previous[
        "transfer_fee"
    ]

    if pd.notna(fee):

        record[
            "previous_transfer_was_free"
        ] = int(
            fee == 0
        )


    # --------------------------------------------------------
    # Fee / market value ratio
    # --------------------------------------------------------

    transfer_mv = previous[
        "market_value_in_eur"
    ]

    if (
        pd.notna(fee)
        and pd.notna(transfer_mv)
        and transfer_mv > 0
    ):

        record[
            "previous_transfer_fee_to_mv"
        ] = (
            fee / transfer_mv
        )


    results.append(
        record
    )


# ============================================================
# OUTPUT DATAFRAME
# ============================================================

features = pd.DataFrame(
    results
)


features[
    "number_of_previous_transfers"
] = (
    features[
        "number_of_previous_transfers"
    ]
    .fillna(0)
    .astype(int)
)


# ============================================================
# COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("TRANSFER FEATURE COVERAGE")
print("=" * 70)


for season in SEASONS:

    temp = features[
        features["season"] == season
    ]

    n = len(temp)

    has_transfer = (
        temp[
            "previous_transfer_date"
        ]
        .notna()
        .sum()
    )

    has_fee = (
        temp[
            "previous_transfer_fee"
        ]
        .notna()
        .sum()
    )

    print(
        f"{season}: "
        f"{n:,} rows | "
        f"previous transfer: "
        f"{has_transfer:,} "
        f"({has_transfer / n * 100:.1f}%) | "
        f"fee available: "
        f"{has_fee:,} "
        f"({has_fee / n * 100:.1f}%)"
    )


# ============================================================
# SANITY CHECKS
# ============================================================

print("\n" + "=" * 70)
print("SANITY CHECKS")
print("=" * 70)


invalid_dates = features[
    (
        features[
            "previous_transfer_date"
        ].notna()
    )
    &
    (
        features[
            "previous_transfer_date"
        ]
        >
        features[
            "valuation_cutoff_date"
        ]
    )
]


print(
    "Transfers after cutoff:",
    len(invalid_dates)
)


duplicates = features.duplicated(
    [
        "player_name",
        "season"
    ]
).sum()


print(
    "Duplicate player-season rows:",
    duplicates
)


print(
    "Output rows:",
    len(features)
)


print(
    "Expected rows:",
    len(ml)
)


# ============================================================
# SAVE
# ============================================================

features.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print(
    f"\nTransfer features saved to:\n"
    f"{OUTPUT_PATH}"
)

print(
    f"\nMapping audit saved to:\n"
    f"{AUDIT_PATH}"
)

print(
    "\nIMPORTANT:"
)

print(
    "The original 41-feature dataset was NOT modified."
)