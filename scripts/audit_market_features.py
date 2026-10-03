import pandas as pd
import numpy as np
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location

BASE = f"{_REPO_ROOT}"

PATH = (
    BASE +
    "/data/processed/ml_ready_dataset_position_enriched.csv"
)

df = pd.read_csv(PATH)

print("=" * 70)
print("MARKET / TRANSFER FEATURE AUDIT")
print("=" * 70)

print(f"\nDataset shape: {df.shape}")

# ============================================================
# 1. MARKET VALUE COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("1. MARKET VALUE COLUMNS")
print("=" * 70)

market_keywords = [
    "market",
    "value",
    "fee"
]

market_cols = [
    col for col in df.columns
    if any(
        keyword in col.lower()
        for keyword in market_keywords
    )
]

for col in market_cols:
    print(f"{col:45} | dtype={df[col].dtype} | "
          f"non-null={df[col].notna().sum()}/{len(df)}")


# ============================================================
# 2. TRANSFER COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("2. TRANSFER COLUMNS")
print("=" * 70)

transfer_keywords = [
    "transfer",
    "loan",
    "fee",
    "from",
    "to"
]

transfer_cols = [
    col for col in df.columns
    if any(
        keyword in col.lower()
        for keyword in transfer_keywords
    )
]

for col in transfer_cols:
    print(f"{col:45} | dtype={df[col].dtype} | "
          f"non-null={df[col].notna().sum()}/{len(df)}")


# ============================================================
# 3. CLUB / TEAM COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("3. CLUB / TEAM COLUMNS")
print("=" * 70)

club_keywords = [
    "team",
    "club",
    "league",
    "position"
]

club_cols = [
    col for col in df.columns
    if any(
        keyword in col.lower()
        for keyword in club_keywords
    )
]

for col in club_cols:
    print(f"{col:45} | dtype={df[col].dtype}")


# ============================================================
# 4. SHOW ALL COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("4. ALL DATASET COLUMNS")
print("=" * 70)

for i, col in enumerate(df.columns, 1):
    print(f"{i:3}. {col}")


# ============================================================
# 5. MARKET VALUE COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("5. MARKET VALUE COVERAGE")
print("=" * 70)

possible_value_cols = [
    col for col in df.columns
    if "market_value" in col.lower()
    or "marketvalue" in col.lower()
]

for col in possible_value_cols:

    print(
        f"\n{col}"
    )

    print(
        f"  Non-null: {df[col].notna().sum()}"
    )

    print(
        f"  Missing:  {df[col].isna().sum()}"
    )

    if pd.api.types.is_numeric_dtype(df[col]):

        print(
            f"  Min:      {df[col].min()}"
        )

        print(
            f"  Max:      {df[col].max()}"
        )


# ============================================================
# 6. TRANSFER COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("6. TRANSFER DATA COVERAGE")
print("=" * 70)

for col in transfer_cols:

    non_null = df[col].notna().sum()

    unique = df[col].nunique(
        dropna=True
    )

    print(
        f"{col:45} "
        f"non-null={non_null:4}/{len(df)} "
        f"unique={unique}"
    )


# ============================================================
# 7. SAMPLE TRANSFER RECORDS
# ============================================================

print("\n" + "=" * 70)
print("7. SAMPLE TRANSFER RECORDS")
print("=" * 70)

# Pick rows where transfer information exists
if "transfer_fee" in df.columns:

    transfer_sample = df[
        df["transfer_fee"].notna()
    ].copy()

    print(
        transfer_sample[
            [
                col
                for col in [
                    "player_name",
                    "season",
                    "current_market_value_eur",
                    "transfer_fee",
                    "transfer_to",
                    "transfer_from",
                    "is_loan",
                    "transfer_status"
                ]
                if col in df.columns
            ]
        ]
        .head(20)
        .to_string(index=False)
    )


# ============================================================
# 8. PLAYER-SEASON MARKET VALUE HISTORY
# ============================================================

print("\n" + "=" * 70)
print("8. MARKET VALUE HISTORY")
print("=" * 70)

if "player_name" in df.columns:

    value_cols = [
        col
        for col in [
            "player_name",
            "season",
            "current_market_value_eur",
            "next_market_value_eur",
            "mv_change_1y_pct"
        ]
        if col in df.columns
    ]

    sample_players = (
        df["player_name"]
        .value_counts()
        .head(10)
        .index
    )

    history = (
        df[
            df["player_name"].isin(
                sample_players
            )
        ][value_cols]
        .sort_values(
            ["player_name", "season"]
        )
    )

    print(
        history.to_string(
            index=False
        )
    )


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)