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
    / "ml_ready_dataset_position_enriched.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ml_ready_dataset_per90_enriched.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LOADING POSITION-ENRICHED DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(
    "Original shape:",
    df.shape
)


# ============================================================
# CHECK MINUTES
# ============================================================

if "pl_timePlayed" not in df.columns:

    raise ValueError(
        "pl_timePlayed was not found."
    )


minutes = pd.to_numeric(
    df["pl_timePlayed"],
    errors="coerce"
)


print(
    "\nRows with PL minutes:",
    minutes.notna().sum()
)

print(
    "Rows with zero minutes:",
    (minutes == 0).sum()
)


# ============================================================
# COLUMNS TO CONVERT
# ============================================================

# We only convert PL Stats numeric columns.
pl_columns = [
    col
    for col in df.columns
    if col.startswith("pl_")
]


# Don't create pl_timePlayed_per90.
# Don't transform columns that are already rates/percentages.
exclude_patterns = [
    "timePlayed",
    "percentage",
    "Percentage",
    "pct",
    "per90",
]


per90_columns = []

for col in pl_columns:

    if col == "pl_timePlayed":
        continue

    if any(
        pattern in col
        for pattern in exclude_patterns
    ):
        continue

    if not pd.api.types.is_numeric_dtype(
        df[col]
    ):
        continue

    per90_columns.append(col)


print(
    "\nPL numeric columns considered:",
    len(per90_columns)
)


# ============================================================
# CREATE PER-90 FEATURES
# ============================================================

created = 0

for col in per90_columns:

    new_col = (
        col
        .replace(
            "pl_",
            "pl_",
            1
        )
        + "_per90"
    )

    # Avoid division by zero.
    df[new_col] = np.where(
        minutes > 0,
        df[col] / minutes * 90,
        np.nan
    )

    created += 1


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 70)
print("PER-90 FEATURES CREATED")
print("=" * 70)

print(
    "Original columns:",
    len(pd.read_csv(INPUT_FILE, nrows=1).columns)
)

print(
    "Final columns:",
    len(df.columns)
)

print(
    "New per-90 columns:",
    created
)

print(
    "\nExample per-90 columns:"
)

example_columns = [
    col
    for col in df.columns
    if col.endswith("_per90")
]

for col in example_columns[:30]:
    print(
        " -",
        col
    )


print(
    "\nSaved to:"
)

print(
    OUTPUT_FILE
)