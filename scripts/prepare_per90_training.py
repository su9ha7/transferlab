import pandas as pd
import numpy as np
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    f"{_REPO_ROOT}"
)

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ml_ready_dataset_per90_enriched.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "training_matrix_per90_enriched.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LOADING PER-90 ENRICHED DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(
    "Shape:",
    df.shape
)


# ============================================================
# TARGET
# ============================================================

TARGET = "next_market_value_eur"

if TARGET not in df.columns:

    raise ValueError(
        f"Target '{TARGET}' not found."
    )

y = df[TARGET].copy()


# ============================================================
# SEASON
# ============================================================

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


future_columns = {
    "next_market_value_eur",
    "next_season",
}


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


columns_to_drop = [
    col
    for col in columns_to_drop
    if col in df.columns
]


# ============================================================
# CREATE FEATURES
# ============================================================

X = df.drop(
    columns=columns_to_drop,
    errors="ignore"
).copy()


# ============================================================
# POSITION ENCODING
# ============================================================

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
# NUMERIC FEATURES ONLY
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
    "\nNumber of numeric features:",
    len(X.columns)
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
        "Completely empty features removed:",
        len(empty_features)
    )

    X = X.drop(
        columns=empty_features
    )


# ============================================================
# MISSING VALUES
# ============================================================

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
    "\nFeatures with missing values:",
    len(missing_features)
)

print(
    "\nTop 15:"
)

print(
    missing_features.head(15)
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
# SPLIT REPORT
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
# VERIFY
# ============================================================

print("\nRemaining missing values:")

print(
    "Train:",
    X_train.isna().sum().sum()
)

print(
    "Validation:",
    X_validation.isna().sum().sum()
)

print(
    "Test:",
    X_test.isna().sum().sum()
)


# ============================================================
# BUILD FINAL MATRIX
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
print("PER-90 TRAINING MATRIX READY")
print("=" * 70)

print(
    "Final shape:",
    final_matrix.shape
)

print(
    "Model features:",
    len(X_train.columns)
)

print(
    "Train rows:",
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
    "\nSaved to:"
)

print(
    OUTPUT_FILE
)