import pandas as pd
from pathlib import Path
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location

ROOT = Path(f"{_REPO_ROOT}")

SOURCE_DIR = (
    ROOT
    / "data"
    / "raw"
    / "pl_archive"
    / "Premier-League-Stats-main"
    / "pl_stats"
    / "players"
    / "by_position"
)

for folder_name in ["Defender", "Midfielder", "Forward"]:

    folder = SOURCE_DIR / folder_name

    files = sorted(folder.glob("*.csv"))

    print("\n" + "=" * 60)
    print(folder_name)
    print("=" * 60)

    if not files:
        print("No files found")
        continue

    df = pd.read_csv(files[0])

    print("Example file:", files[0].name)
    print("Season column values:")

    if "season" in df.columns:
        print(df["season"].unique())
    else:
        print("NO SEASON COLUMN")

    print("\nColumns:")
    print(df.columns.tolist())