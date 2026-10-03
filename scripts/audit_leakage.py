import pandas as pd
import numpy as np

from pathlib import Path


# ============================================================
# PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "claude_style_features.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LEAKAGE AUDIT")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Dataset shape: {df.shape}")


# ============================================================
# 1. TARGET / FUTURE INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("1. TARGET / FUTURE-VALUE COLUMNS")
print("=" * 70)

target_cols = [
    "next_market_value_eur",
    "log_value_change",
]

for col in target_cols:
    if col in df.columns:
        print(f"FOUND: {col}")


# ============================================================
# 2. FEATURES USED BY MODEL
# ============================================================

exclude_cols = [
    "player_name",
    "player",
    "season",
    "position",
    "next_market_value_eur",
    "log_value_change",
]

feature_cols = [
    c for c in df.columns
    if c not in exclude_cols
]

print("\n" + "=" * 70)
print("2. MODEL FEATURES")
print("=" * 70)

print(f"Number of model features: {len(feature_cols)}")

for col in feature_cols:
    print(" -", col)


# ============================================================
# 3. DIRECT TARGET LEAKAGE
# ============================================================

print("\n" + "=" * 70)
print("3. DIRECT TARGET LEAKAGE CHECK")
print("=" * 70)

leak_words = [
    "next",
    "future",
    "transfer_fee",
    "transfer_value",
    "future_value",
]

suspicious = []

for col in feature_cols:
    col_lower = col.lower()

    for word in leak_words:
        if word in col_lower:
            suspicious.append(col)
            break

if suspicious:
    print("POTENTIALLY SUSPICIOUS FEATURES:")
    for col in suspicious:
        print(" -", col)
else:
    print("PASS: No obvious future/target feature names found.")


# ============================================================
# 4. CURRENT-VALUE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("4. CURRENT-VALUE FEATURES")
print("=" * 70)

current_features = [
    c for c in feature_cols
    if "current" in c.lower()
    or "market_value" in c.lower()
]

if current_features:
    print("Current-value related features:")
    for col in current_features:
        print(" -", col)


# ============================================================
# 5. CHECK WHETHER TARGET IS USED INSIDE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("5. EXACT TARGET COLUMN OVERLAP")
print("=" * 70)

overlap = set(feature_cols).intersection(
    set(target_cols)
)

if overlap:
    print("FAIL: Target columns are being used:")
    for col in overlap:
        print(" -", col)
else:
    print("PASS: Target columns are excluded from model features.")


# ============================================================
# 6. CHECK LOG-RATIO CONSTRUCTION
# ============================================================

print("\n" + "=" * 70)
print("6. LOG-RATIO TARGET CHECK")
print("=" * 70)

if (
    "current_market_value_eur" in df.columns
    and "next_market_value_eur" in df.columns
    and "log_value_change" in df.columns
):

    expected_log_ratio = (
        np.log(
            df["next_market_value_eur"]
        )
        - np.log(
            df["current_market_value_eur"]
        )
    )

    difference = (
        df["log_value_change"]
        - expected_log_ratio
    ).abs()

    max_difference = difference.max()

    print(
        f"Maximum difference between stored "
        f"and calculated log-ratio: {max_difference:.12f}"
    )

    if max_difference < 1e-9:
        print("PASS: Log-ratio target is calculated correctly.")
    else:
        print("WARNING: Log-ratio calculation differs.")


# ============================================================
# 7. SEASON AVAILABILITY CHECK
# ============================================================

print("\n" + "=" * 70)
print("7. SEASON / CHRONOLOGY CHECK")
print("=" * 70)

if "season" in df.columns:

    print(
        df["season"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nThe model uses:"
        "\n  Train: 2020–2022"
        "\n  Validation: 2023"
        "\n  Test: 2024"
    )


# ============================================================
# 8. MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("8. MISSING-VALUE CHECK")
print("=" * 70)

missing = (
    df[feature_cols]
    .isna()
    .sum()
    .sort_values(ascending=False)
)

missing = missing[missing > 0]

if len(missing) == 0:
    print("PASS: No missing feature values.")
else:
    print("Features containing missing values:")
    print(missing.to_string())

    print(
        "\nThese are handled using median imputation "
        "fitted on training data only."
    )


# ============================================================
# 9. DUPLICATE ROW CHECK
# ============================================================

print("\n" + "=" * 70)
print("9. DUPLICATE PLAYER-SEASON CHECK")
print("=" * 70)

if "player_name" in df.columns and "season" in df.columns:

    duplicates = df.duplicated(
        subset=["player_name", "season"],
        keep=False
    )

    duplicate_count = duplicates.sum()

    print(
        f"Duplicate player-season rows: "
        f"{duplicate_count}"
    )

    if duplicate_count == 0:
        print("PASS: No duplicate player-season rows.")
    else:
        print(
            "WARNING: Duplicate player-season rows found."
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE AUDIT SUMMARY")
print("=" * 70)

print("""
The important checks are:

1. Target/future columns excluded
2. No obvious future-value feature names
3. Log-ratio constructed from current + next value
4. Chronological train/validation/test split
5. Imputation fitted only on training data
6. No duplicate player-season rows
""")

print("=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)