from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
data_folder = PROJECT_ROOT / "data"

for file in data_folder.rglob("*.csv"):
    print("\n" + "=" * 70)
    print("FILE:", file.relative_to(PROJECT_ROOT))

    try:
        df = pd.read_csv(file, nrows=3, low_memory=False)
        print("Columns:", list(df.columns))
        print("Sample rows:", len(df))
    except Exception as e:
        print("Could not read:", e)
        from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

for item in PROJECT_ROOT.rglob("*"):
    if item.is_file():
        print(item.relative_to(PROJECT_ROOT))