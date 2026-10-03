import pandas as pd
import numpy as np
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ml_ready_dataset_position_enriched.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "training_matrix_position_enriched.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING POSITION-ENRICHED DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("Shape:", df.shape)


# ============================================================
# TARGET
# ============================================================

TARGET = "next_market_value_eur"

if TARGET not in df.columns:

    raise ValueError(
        f"Target '{TARGET}' not found in dataset."
    )

print(
    "Target:",
    TARGET
)


# ============================================================
# CREATE SEASON YEAR
# ============================================================

# Works whether season is stored as:
# 2020
# 2020-21
# 2020/21
# etc.

df["season_year"] = (
    df["season"]
    .astype(str)
    .str.extract(r"(\d{4})")[0]
)

print("\nSeason distribution:")

print(
    df["season_year"]
    .value_counts()
    .sort_index()
)


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    [
        "season_year",
        "player_name"
    ]
).reset_index(drop=True)


# ============================================================
# TARGET AND FEATURES
# ============================================================

# IMPORTANT:
# Extract target BEFORE removing future columns.

y = df[TARGET].copy()


# ============================================================
# COLUMNS TO EXCLUDE
# ============================================================

identifier_columns = {
    "player_id",
    "player_name",
    "name",
    "short_name",
    "team",
    "team_name",
    "season",
    "season_year",
    "position",
}


# These are information that should not be used as predictors.
future_columns = {
    "next_market_value_eur",
    "next_season",
}


# Current transfer-event fields.
# We keep current_market_value_eur.
transfer_columns = {
    "transfer_fee",
    "transfer_status",
    "transfer_to",
    "transfer_from",
    "is_loan",
}


columns_to_drop = (
    identifier_columns
    | future_columns
    | transfer_columns
)


# Only drop columns that actually exist.

columns_to_drop = [
    col
    for col in columns_to_drop
    if col in df.columns
]


print("\nColumns excluded:")

for col in sorted(columns_to_drop):

    print(
        " -",
        col
    )


# ============================================================
# CREATE FEATURE DATAFRAME
# ============================================================

X = df.drop(
    columns=columns_to_drop,
    errors="ignore"
).copy()


# ============================================================
# POSITION ENCODING
# ============================================================

# Position is useful information, so convert it to
# numerical one-hot columns.

if "position" in df.columns:

    position_dummies = pd.get_dummies(
        df["position"],
        prefix="position",
        dtype=int
    )

    X = pd.concat(
        [
            X,
            position_dummies
        ],
        axis=1
    )


# ============================================================
# KEEP NUMERIC FEATURES ONLY
# ============================================================

feature_columns = [
    col
    for col in X.columns
    if pd.api.types.is_numeric_dtype(
        X[col]
    )
]


X = X[
    feature_columns
].copy()


print(
    "\nNumeric model features:",
    len(feature_columns)
)


# ============================================================
# REMOVE COMPLETELY EMPTY FEATURES
# ============================================================

empty_features = [
    col
    for col in X.columns
    if X[col].isna().all()
]


if empty_features:

    print(
        "\nCompletely empty features removed:",
        len(empty_features)
    )

    X = X.drop(
        columns=empty_features
    )


# ============================================================
# MISSING VALUE REPORT
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUE REPORT")
print("=" * 70)

missing_counts = (
    X.isna()
    .sum()
    .sort_values(
        ascending=False
    )
)

missing_features = missing_counts[
    missing_counts > 0
]


print(
    "Features containing missing values:",
    len(missing_features)
)


print(
    "\nTop 20:"
)

print(
    missing_features.head(20)
)


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

train_mask = df["season_year"].isin(
    [
        "2020",
        "2021",
        "2022"
    ]
)

validation_mask = (
    df["season_year"] == "2023"
)

test_mask = (
    df["season_year"] == "2024"
)


X_train = X.loc[
    train_mask
].copy()

y_train = y.loc[
    train_mask
].copy()


X_validation = X.loc[
    validation_mask
].copy()

y_validation = y.loc[
    validation_mask
].copy()


X_test = X.loc[
    test_mask
].copy()

y_test = y.loc[
    test_mask
].copy()


# ============================================================
# CHECK SPLIT
# ============================================================

print("\n" + "=" * 70)
print("CHRONOLOGICAL SPLIT")
print("=" * 70)

print(
    "Train:",
    len(X_train)
)

print(
    "Validation:",
    len(X_validation)
)

print(
    "Test:",
    len(X_test)
)


# ============================================================
# TRAIN-ONLY MEDIAN IMPUTATION
# ============================================================

# VERY IMPORTANT:
# Medians are calculated ONLY from training data.
#
# Validation and test data never influence these values.

train_medians = X_train.median(
    numeric_only=True
)


X_train = X_train.fillna(
    train_medians
)

X_validation = X_validation.fillna(
    train_medians
)

X_test = X_test.fillna(
    train_medians
)


# ============================================================
# VERIFY NO MISSING VALUES
# ============================================================

remaining_train_missing = (
    X_train.isna()
    .sum()
    .sum()
)

remaining_validation_missing = (
    X_validation.isna()
    .sum()
    .sum()
)

remaining_test_missing = (
    X_test.isna()
    .sum()
    .sum()
)


print("\nRemaining missing values:")

print(
    "Train:",
    remaining_train_missing
)

print(
    "Validation:",
    remaining_validation_missing
)

print(
    "Test:",
    remaining_test_missing
)


# ============================================================
# CREATE FINAL MATRIX
# ============================================================

train_matrix = X_train.copy()

train_matrix[TARGET] = (
    y_train.values
)

train_matrix["dataset_split"] = (
    "train"
)


validation_matrix = X_validation.copy()

validation_matrix[TARGET] = (
    y_validation.values
)

validation_matrix["dataset_split"] = (
    "validation"
)


test_matrix = X_test.copy()

test_matrix[TARGET] = (
    y_test.values
)

test_matrix["dataset_split"] = (
    "test"
)


final_matrix = pd.concat(
    [
        train_matrix,
        validation_matrix,
        test_matrix
    ],
    ignore_index=True
)


# ============================================================
# SAVE
# ============================================================

final_matrix.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("TRAINING MATRIX READY")
print("=" * 70)

print(
    "Final matrix shape:",
    final_matrix.shape
)

print(
    "Model features:",
    len(X_train.columns)
)

print(
    "\nTrain rows:",
    len(X_train)
)

print(
    "Validation rows:",
    len(X_validation)
)

print(
    "Test rows:",
    len(X_test)
)

print(
    "\nTarget:",
    TARGET
)

print(
    "\nTarget statistics:"
)

print(
    y.describe()
)

print(
    "\nSaved to:"
)

print(
    OUTPUT_FILE
)