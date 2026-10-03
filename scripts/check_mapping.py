import pandas as pd
from pathlib import Path

file_path = (
    Path(__file__).resolve().parents[1]
    / "mappings"
    / "reep_provider_mapping.csv"
)

df = pd.read_csv(file_path, low_memory=False)

for column in ["transfermarkt_id", "understat_id"]:
    duplicates = df[
        df[column].notna()
        & df[column].duplicated(keep=False)
    ].sort_values(column)

    print(f"\n--- {column} duplicates ---")

    if duplicates.empty:
        print("None")
    else:
        print(
            duplicates[
                ["reep_id", "name", "date_of_birth", "nationality", column]
            ].to_string(index=False)
        )