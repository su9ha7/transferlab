import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\SAI SUDHISH\Desktop\transferlab")

FILE = (
    ROOT
    / "data"
    / "processed"
    / "ml_ready_dataset_position_enriched.csv"
)

df = pd.read_csv(FILE)

print("=" * 70)
print("DATASET")
print("=" * 70)

print("Shape:", df.shape)

print("\nColumns containing 'market':")

for col in df.columns:

    if "market" in col.lower():
        print(" -", col)


print("\nColumns containing 'value':")

for col in df.columns:

    if "value" in col.lower():
        print(" -", col)


print("\nColumns containing 'next':")

for col in df.columns:

    if "next" in col.lower():
        print(" -", col)


print("\nLAST 20 COLUMNS:")

for col in df.columns[-20:]:
    print(" -", col)