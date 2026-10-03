import pandas as pd
from pathlib import Path

file_path = (
    Path(__file__).resolve().parents[1]
    / "mappings"
    / "reep_provider_mapping_clean.csv"
)

df = pd.read_csv(file_path, dtype=str, keep_default_na=False)

print("Total rows:", len(df))

for column in [
    "reep_id",
    "transfermarkt_id",
    "fbref_id",
    "understat_id",
]:
    valid = df[column].ne("")

    print(
        f"{column}:",
        "valid IDs =", valid.sum(),
        "| unique IDs =", df.loc[valid, column].nunique(),
        "| duplicates =", df.loc[valid, column].duplicated().sum()
    )