import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

input_file = PROJECT_ROOT / "mappings" / "reep_provider_mapping.csv"
clean_file = PROJECT_ROOT / "mappings" / "reep_provider_mapping_clean.csv"
report_file = PROJECT_ROOT / "reports" / "duplicate_provider_ids.csv"

report_file.parent.mkdir(exist_ok=True)

print("Loading mapping...")

df = pd.read_csv(input_file, dtype=str, keep_default_na=False)

provider_columns = [
    "transfermarkt_id",
    "fbref_id",
    "understat_id",
]

duplicate_rows = []

for column in provider_columns:
    valid_ids = df[column].ne("")

    duplicated = (
        valid_ids
        & df[column].duplicated(keep=False)
    )

    suspicious = df[duplicated].copy()

    if not suspicious.empty:
        suspicious.insert(0, "duplicate_source", column)
        duplicate_rows.append(suspicious)

        # Remove duplicated IDs from the clean mapping.
        # We retain the player records but prevent unsafe joins.
        df.loc[duplicated, column] = ""

# Save duplicate report
if duplicate_rows:
    duplicates_report = pd.concat(duplicate_rows, ignore_index=True)
else:
    duplicates_report = pd.DataFrame()

duplicates_report.to_csv(report_file, index=False)

# Save cleaned mapping
df.to_csv(clean_file, index=False)

print("\nFinished!")
print("Original rows:", len(df))
print("Clean mapping saved to:", clean_file)
print("Duplicate report saved to:", report_file)
print("Duplicate records found:", len(duplicates_report))