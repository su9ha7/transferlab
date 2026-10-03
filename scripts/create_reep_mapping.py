import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

input_file = PROJECT_ROOT / "data" / "raw" / "reep" / "people.csv"
output_folder = PROJECT_ROOT / "mappings"
output_folder.mkdir(exist_ok=True)

print("Loading reep data...")

df = pd.read_csv(input_file, low_memory=False)

# Keep only football-player records
players = df[df["type"].eq("player")].copy()

# Keep only the fields needed for our project
mapping_columns = [
    "reep_id",
    "name",
    "date_of_birth",
    "nationality",
    "position",
    "key_transfermarkt",
    "key_fbref",
    "key_understat",
]

mapping = players[mapping_columns].copy()

# Rename provider IDs
mapping = mapping.rename(columns={
    "key_transfermarkt": "transfermarkt_id",
    "key_fbref": "fbref_id",
    "key_understat": "understat_id",
})

# Save the mapping
output_file = output_folder / "reep_provider_mapping.csv"
mapping.to_csv(output_file, index=False)

print("\nFinished!")
print("Total player records:", len(mapping))
print("With Transfermarkt ID:", mapping["transfermarkt_id"].notna().sum())
print("With FBref ID:", mapping["fbref_id"].notna().sum())
print("With Understat ID:", mapping["understat_id"].notna().sum())
print("\nSaved to:", output_file)