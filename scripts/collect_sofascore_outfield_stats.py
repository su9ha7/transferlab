import time
import pandas as pd
from pathlib import Path
from curl_cffi import requests
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location

ROOT = Path(f"{_REPO_ROOT}")
OUT = ROOT / "data" / "processed" / "sofascore_outfield_season_stats.csv"

SEASONS = {
    2020: 29415,
    2021: 37036,
    2022: 41886,
    2023: 52186,
    2024: 61627,
}

BASE_URL = "https://www.sofascore.com/api/v1"

session = requests.Session(impersonate="chrome")

rows = []

for season, season_id in SEASONS.items():

    print(f"\n========== {season}/{str(season + 1)[-2:]} ==========")

    # Get player IDs from the season endpoint
    url = f"{BASE_URL}/unique-tournament/17/season/{season_id}/statistics"

    r = session.get(
        url,
        params={
            "limit": 100,
            "offset": 0,
            "order": "-rating",
        },
        timeout=30,
    )
    r.raise_for_status()

    data = r.json()
    results = data.get("results", [])

    # The endpoint is paginated
    total_pages = data.get("pages", 1)

    players = {}

    for page in range(total_pages):
        if page > 0:
            r = session.get(
                url,
                params={
                    "limit": 100,
                    "offset": page * 100,
                    "order": "-rating",
                },
                timeout=30,
            )
            r.raise_for_status()
            results = r.json().get("results", [])

        for item in results:
            player = item.get("player", {})
            player_id = player.get("id")

            if player_id:
                players[player_id] = {
                    "player_id": player_id,
                    "player_name": player.get("name"),
                    "team": item.get("team", {}).get("name"),
                }

    print("Players found:", len(players))

    # Get actual statistics for each player
    for i, p in enumerate(players.values(), start=1):

        player_id = p["player_id"]

        stats_url = (
            f"{BASE_URL}/player/{player_id}"
            f"/unique-tournament/17/season/{season_id}"
            f"/statistics/overall"
        )

        try:
            r = session.get(stats_url, timeout=30)

            if r.status_code != 200:
                continue

            stats_data = r.json()
            stats = stats_data.get("statistics")

            if not stats:
                continue

            # Skip goalkeepers
            # We identify them using the presence of goalkeeper-specific stats.
            if stats.get("saves", 0) > 0 or stats.get("goalsPrevented") is not None:
                continue

            row = dict(stats)
            row["season"] = season
            row["season_id"] = season_id
            row["player_id"] = player_id
            row["player_name"] = p["player_name"]
            row["team"] = (
                stats_data.get("team", {}).get("name")
                if isinstance(stats_data.get("team"), dict)
                else p["team"]
            )

            rows.append(row)

            if i % 50 == 0:
                print(f"  Processed {i}/{len(players)}")

            time.sleep(0.08)

        except Exception as e:
            print(f"  Failed {player_id}: {e}")

    print("Season complete.")

df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError("No outfield statistics were collected.")

df.to_csv(OUT, index=False)

print("\n========== DONE ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("\nSeasons:")
print(df["season"].value_counts().sort_index())

print("\nSaved:")
print(OUT)