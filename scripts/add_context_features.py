import pandas as pd
import numpy as np

from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "claude_style_features.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("ADDING CONTEXT / MOMENTUM FEATURES")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Original shape: {df.shape}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required = [
    "current_market_value_eur",
    "minutes_played",
    "season",
    "position",
]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ============================================================
# PLAYER IDENTIFIER
# ============================================================

# Prefer player ID if available in the original data.
# claude_style_features may not contain it, so use player name.

if "player_id" in df.columns:
    player_key = "player_id"

elif "player_name" in df.columns:
    player_key = "player_name"

elif "player" in df.columns:
    player_key = "player"

else:
    raise ValueError(
        "No player identifier found."
    )


print(f"Player identifier: {player_key}")


# ============================================================
# SORT CHRONOLOGICALLY
# ============================================================

df = df.sort_values(
    [player_key, "season"]
).reset_index(drop=True)


# ============================================================
# 1. MARKET-VALUE CHANGE FROM PREVIOUS SEASON
# ============================================================

print("\nAdding market-value momentum...")

previous_market_value = (
    df.groupby(player_key)["current_market_value_eur"]
    .shift(1)
)

previous_market_value = previous_market_value.replace(
    0,
    np.nan
)

df["mv_change_1y_pct"] = (
    (
        df["current_market_value_eur"]
        - previous_market_value
    )
    / previous_market_value
)


# ============================================================
# 2. MINUTES CHANGE FROM PREVIOUS SEASON
# ============================================================

print("Adding minutes momentum...")

previous_minutes = (
    df.groupby(player_key)["minutes_played"]
    .shift(1)
)

df["minutes_change_1y"] = (
    df["minutes_played"]
    - previous_minutes
)


# ============================================================
# 3. CURRENT VALUE PERCENTILE
#    WITHIN SEASON + POSITION
# ============================================================

print(
    "Adding within-position market-value percentile..."
)

df["mv_pct_within_position_season"] = (
    df.groupby(
        ["season", "position"]
    )["current_market_value_eur"]
    .rank(
        pct=True,
        method="average"
    )
)


# ============================================================
# 4. MINUTES PERCENTILE
#    WITHIN SEASON + POSITION
# ============================================================

print(
    "Adding within-position minutes percentile..."
)

df["minutes_pct_within_position_season"] = (
    df.groupby(
        ["season", "position"]
    )["minutes_played"]
    .rank(
        pct=True,
        method="average"
    )
)


# ============================================================
# 5. CLEAN INFINITE VALUES
# ============================================================

new_features = [
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
    "minutes_pct_within_position_season",
]

df[new_features] = df[new_features].replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# RESTORE ORIGINAL ORDER
# ============================================================

# Sort back to season/player order for easier inspection.

df = df.sort_values(
    ["season", player_key]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("NEW FEATURES")
print("=" * 70)

for col in new_features:
    print(
        f"{col}: "
        f"{df[col].notna().sum()} non-null / "
        f"{len(df)} total"
    )


print("\nExample rows:")

display_cols = [
    player_key,
    "season",
    "position",
    "current_market_value_eur",
    "minutes_played",
] + new_features

print(
    df[display_cols]
    .head(15)
    .to_string(index=False)
)


print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print(f"New shape: {df.shape}")
print(f"Saved to: {OUTPUT_FILE}")