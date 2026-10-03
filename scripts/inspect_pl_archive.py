import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

file_path = next(
    (
        PROJECT_ROOT / "data" / "raw" / "pl_archive"
    ).rglob("2020-21_all_players_gw.csv")
)

print("Reading:", file_path)

df = pd.read_csv(file_path, nrows=5, low_memory=False)

print("\nColumns:")
print(df.columns.tolist())

print("\nShape of sample:")
print(df.shape)

print("\nSample rows:")
print(df.to_string(index=False))