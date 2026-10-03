import pandas as pd
from pathlib import Path

file_path = Path("../data/raw/reep/people.csv")

df = pd.read_csv(file_path)

print("Columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nNumber of rows:", len(df))