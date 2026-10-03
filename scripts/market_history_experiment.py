import duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATHS
# ============================================================

ROOT = Path(f"{_REPO_ROOT}")

ML_PATH = ROOT / "data" / "processed" / "claude_style_features_context.csv"
DB_PATH = ROOT / "data" / "raw" / "transfermarket" / "transfermarkt-datasets.duckdb"

OUT_PATH = ROOT / "data" / "processed" / "market_history_features_2020_2024.csv"


# ============================================================
# SETTINGS
# ============================================================

BASE_FEATURES = [
    "current_market_value_eur",
    "age",
    "average_league_position",
    "minutes_played",
    "appearances",
    "assists_per_90",
    "expected_goals_per_90",
    "expected_assists_per_90",

    "pos_Attack",
    "pos_Midfield",
    "pos_Defender",
    "pos_Goalkeeper",

    "attack_shots_per_90",
    "attack_shots_on_target_per_90",
    "attack_touches_box_per_90",
    "attack_successful_dribbles_per_90",
    "attack_unsuccessful_dribbles_per_90",

    "midfield_key_passes_per_90",
    "midfield_through_balls_per_90",
    "midfield_passes_per_90",
    "midfield_recoveries_per_90",
    "midfield_tackles_won_per_90",
    "midfield_ground_duels_won_per_90",
    "midfield_ground_duels_per_90",

    "defender_tackles_won_per_90",
    "defender_interceptions_per_90",
    "defender_clearances_per_90",
    "defender_aerial_duels_won_per_90",
    "defender_aerial_duels_per_90",
    "defender_ground_duels_won_per_90",
    "defender_ground_duels_per_90",
    "defender_passes_per_90",

    "goalkeeper_saves_per_90",
    "goalkeeper_goals_prevented_per_90",
    "goalkeeper_clean_sheet_pct",
    "goalkeeper_high_claims_per_90",
    "goalkeeper_punches_per_90",
    "goalkeeper_long_ball_accuracy",

    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]

MARKET_FEATURES = [
    "tm_mv_change_6m_pct",
    "tm_mv_change_12m_pct",
    "tm_mv_trend_12m",
    "tm_mv_volatility_12m",
    "tm_up_revisions_12m",
    "tm_down_revisions_12m",
    "tm_largest_up_revision_pct",
    "tm_largest_down_revision_pct",
    "tm_days_since_update",
]

TARGET = "log_value_change"


# ============================================================
# NAME NORMALIZATION
# ============================================================

def normalize_name(x):
    if pd.isna(x):
        return ""

    x = str(x).lower().strip()

    replacements = {
        "á": "a", "à": "a", "ä": "a", "â": "a",
        "é": "e", "è": "e", "ë": "e", "ê": "e",
        "í": "i", "ì": "i", "ï": "i", "î": "i",
        "ó": "o", "ò": "o", "ö": "o", "ô": "o",
        "ú": "u", "ù": "u", "ü": "u", "û": "u",
        "ñ": "n",
        "ç": "c",
        "š": "s",
        "ž": "z",
        "ğ": "g",
        "ş": "s",
        "ł": "l",
    }

    for a, b in replacements.items():
        x = x.replace(a, b)

    # Remove punctuation
    for ch in [".", ",", "'", '"', "-", "_"]:
        x = x.replace(ch, " ")

    x = " ".join(x.split())

    return x


# ============================================================
# LOAD ML DATA
# ============================================================

print("=" * 70)
print("LOADING ML DATA")
print("=" * 70)

df = pd.read_csv(ML_PATH)

print("ML shape:", df.shape)
print("Seasons:", sorted(df["season"].unique()))

df["name_norm"] = df["player_name"].map(normalize_name)


# ============================================================
# LOAD TRANSFERMARKT DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRANSFERMARKT DATA")
print("=" * 70)

con = duckdb.connect(str(DB_PATH))

tm_players = con.execute("""
    SELECT player_id, name
    FROM players
""").df()

valuations = con.execute("""
    SELECT
        player_id,
        CAST(date AS DATE) AS date,
        market_value_in_eur
    FROM player_valuations
    WHERE market_value_in_eur IS NOT NULL
""").df()

con.close()

print("TM players:", len(tm_players))
print("TM valuations:", len(valuations))

tm_players["name_norm"] = tm_players["name"].map(normalize_name)

valuations["date"] = pd.to_datetime(valuations["date"])


# ============================================================
# BUILD NAME -> TM PLAYER ID MAP
# ============================================================

print("\n" + "=" * 70)
print("MATCHING PLAYERS")
print("=" * 70)

# Only use names that map to exactly ONE Transfermarkt player.
name_counts = tm_players.groupby("name_norm")["player_id"].nunique()

unique_tm = tm_players[
    tm_players["name_norm"].map(name_counts) == 1
].copy()

name_to_id = (
    unique_tm
    .drop_duplicates("name_norm")
    .set_index("name_norm")["player_id"]
    .to_dict()
)

df["tm_player_id"] = df["name_norm"].map(name_to_id)

matched = df["tm_player_id"].notna().sum()
unmatched = len(df) - matched

print(f"Matched:   {matched}/{len(df)}")
print(f"Unmatched: {unmatched}/{len(df)}")

if unmatched > 0:
    print("\nSome unmatched players:")
    print(
        df.loc[
            df["tm_player_id"].isna(),
            ["player_name", "season"]
        ]
        .drop_duplicates()
        .head(30)
        .to_string(index=False)
    )


# ============================================================
# PREPARE VALUATIONS
# ============================================================

valuations = valuations.sort_values(
    ["player_id", "date"]
).reset_index(drop=True)


# ============================================================
# FEATURE BUILDER
# ============================================================

def build_market_features(player_id, season):
    """
    Build strictly historical Transfermarkt market features.

    Season 2020 means 2020/21.
    Prediction cutoff = June 30 of season + 1.

    ONLY valuation observations on/before cutoff are used.
    """

    if pd.isna(player_id):
        return {f: np.nan for f in MARKET_FEATURES}

    player_id = int(player_id)
    season = int(season)

    cutoff = pd.Timestamp(year=season + 1, month=6, day=30)

    hist = valuations[
        (valuations["player_id"] == player_id) &
        (valuations["date"] <= cutoff)
    ].copy()

    if hist.empty:
        return {f: np.nan for f in MARKET_FEATURES}

    hist = hist.sort_values("date")

    # Last known valuation at/before season end
    last_date = hist["date"].iloc[-1]
    last_value = hist["market_value_in_eur"].iloc[-1]

    # Previous 6 and 12 month windows
    date_6m = cutoff - pd.DateOffset(months=6)
    date_12m = cutoff - pd.DateOffset(months=12)

    hist_6m = hist[hist["date"] >= date_6m]
    hist_12m = hist[hist["date"] >= date_12m]

    # --------------------------------------------------------
    # Helper: value closest to a target date, but never future
    # --------------------------------------------------------

    def value_before_or_at(target_date):
        eligible = hist[hist["date"] <= target_date]

        if eligible.empty:
            return np.nan

        return eligible["market_value_in_eur"].iloc[-1]

    value_6m = value_before_or_at(date_6m)
    value_12m = value_before_or_at(date_12m)

    # --------------------------------------------------------
    # Percentage changes
    # --------------------------------------------------------

    if pd.notna(value_6m) and value_6m > 0:
        change_6m = (last_value / value_6m) - 1
    else:
        change_6m = np.nan

    if pd.notna(value_12m) and value_12m > 0:
        change_12m = (last_value / value_12m) - 1
    else:
        change_12m = np.nan

    # --------------------------------------------------------
    # Revision changes
    # --------------------------------------------------------

    revisions = hist_12m["market_value_in_eur"].pct_change().dropna()

    if len(revisions) > 0:
        up_revisions = int((revisions > 0).sum())
        down_revisions = int((revisions < 0).sum())

        largest_up = revisions[revisions > 0].max()
        largest_down = revisions[revisions < 0].min()

        volatility = revisions.std()
    else:
        up_revisions = 0
        down_revisions = 0
        largest_up = np.nan
        largest_down = np.nan
        volatility = np.nan

    # --------------------------------------------------------
    # Trend
    #
    # Linear slope of log market value over time.
    # Positive = rising market value.
    # --------------------------------------------------------

    if len(hist_12m) >= 2:
        x = (
            hist_12m["date"] -
            hist_12m["date"].min()
        ).dt.days.values.astype(float)

        y = np.log1p(
            hist_12m["market_value_in_eur"].values.astype(float)
        )

        if np.ptp(x) > 0:
            trend = np.polyfit(x, y, 1)[0]
        else:
            trend = np.nan
    else:
        trend = np.nan

    # --------------------------------------------------------
    # Days since last update
    # --------------------------------------------------------

    days_since_update = (cutoff - last_date).days

    return {
        "tm_mv_change_6m_pct": change_6m,
        "tm_mv_change_12m_pct": change_12m,
        "tm_mv_trend_12m": trend,
        "tm_mv_volatility_12m": volatility,
        "tm_up_revisions_12m": up_revisions,
        "tm_down_revisions_12m": down_revisions,
        "tm_largest_up_revision_pct": largest_up,
        "tm_largest_down_revision_pct": largest_down,
        "tm_days_since_update": days_since_update,
    }


# ============================================================
# BUILD FEATURES
# ============================================================

print("\n" + "=" * 70)
print("BUILDING MARKET HISTORY FEATURES")
print("=" * 70)

records = []

for i, row in df.iterrows():

    if i % 200 == 0:
        print(f"Processing {i}/{len(df)}...")

    features = build_market_features(
        row["tm_player_id"],
        row["season"]
    )

    records.append(features)

market_df = pd.DataFrame(records)

df = pd.concat(
    [
        df.reset_index(drop=True),
        market_df.reset_index(drop=True)
    ],
    axis=1
)


# ============================================================
# COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("FEATURE COVERAGE")
print("=" * 70)

for col in MARKET_FEATURES:
    coverage = df[col].notna().mean() * 100
    print(f"{col:35s}: {coverage:6.1f}%")


# ============================================================
# SAVE FEATURE DATASET
# ============================================================

df.to_csv(OUT_PATH, index=False)

print("\nSaved:")
print(OUT_PATH)


# ============================================================
# MODEL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("ROLLING VALIDATION")
print("=" * 70)


def run_validation(features, label):

    results = []

    for val_season in [2021, 2022, 2023]:

        train = df[df["season"] < val_season].copy()
        val = df[df["season"] == val_season].copy()

        X_train = train[features].copy()
        X_val = val[features].copy()

        y_train = train[TARGET]
        y_val = val[TARGET]

        # Median imputation fitted ONLY on training data
        imputer = SimpleImputer(strategy="median")

        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)

        model = RandomForestRegressor(
            n_estimators=500,
            max_features=0.5,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train_imp, y_train)

        pred_log = model.predict(X_val_imp)

        # Convert log change back to euro value
        pred_value = (
            val["current_market_value_eur"].values
            * np.exp(pred_log)
        )

        actual_value = val["next_market_value_eur"].values

        mae = mean_absolute_error(
            actual_value,
            pred_value
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_value,
                pred_value
            )
        )

        baseline_pred = val["current_market_value_eur"].values

        baseline_mae = mean_absolute_error(
            actual_value,
            baseline_pred
        )

        improvement = (
            1 - mae / baseline_mae
        ) * 100

        results.append({
            "season": val_season,
            "mae": mae,
            "rmse": rmse,
            "baseline_mae": baseline_mae,
            "improvement_pct": improvement
        })

        print(
            f"{val_season}: "
            f"MAE €{mae:,.0f} | "
            f"RMSE €{rmse:,.0f} | "
            f"Improvement {improvement:.2f}%"
        )

    results_df = pd.DataFrame(results)

    print("\nMean:")
    print(
        f"MAE: €{results_df['mae'].mean():,.0f}"
    )

    print(
        f"RMSE: €{results_df['rmse'].mean():,.0f}"
    )

    print(
        f"Mean improvement: "
        f"{results_df['improvement_pct'].mean():.2f}%"
    )

    return results_df


# ============================================================
# BASE MODEL
# ============================================================

print("\n")
print("############################")
print("# BASE — 41 FEATURES")
print("############################")

base_results = run_validation(
    BASE_FEATURES,
    "BASE"
)


# ============================================================
# MARKET HISTORY MODEL
# ============================================================

print("\n")
print("############################")
print("# MARKET HISTORY — 50 FEATURES")
print("############################")

market_results = run_validation(
    BASE_FEATURES + MARKET_FEATURES,
    "MARKET_HISTORY"
)


# ============================================================
# COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

base_mean = base_results["mae"].mean()
market_mean = market_results["mae"].mean()

delta = (
    (base_mean - market_mean)
    / base_mean
) * 100

print(f"Base MAE:         €{base_mean:,.0f}")
print(f"Market-history:   €{market_mean:,.0f}")
print(f"Change:           {delta:+.2f}%")

if delta > 0:
    print("\nMarket history IMPROVED the model.")
else:
    print("\nMarket history DID NOT improve the model.")

print("\nDone.")