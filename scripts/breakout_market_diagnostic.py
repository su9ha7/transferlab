import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


ROOT = Path(f"{_REPO_ROOT}")

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "market_acceleration_features_2020_2024.csv"
)


# ============================================================
# FEATURES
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

    "tm_mv_change_3m_pct",
    "tm_recent_6m_change_pct",
    "tm_previous_6m_change_pct",
    "tm_trend_recent_6m",
    "tm_trend_previous_6m",
    "tm_trend_acceleration",
    "tm_revisions_3m",
    "tm_largest_up_revision_3m",
    "tm_largest_down_revision_3m",
    "tm_last_revision_pct",
]


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print("Rows:", len(df))


# ============================================================
# BREAKOUT TARGET
# ============================================================

df["breakout_ratio"] = (
    df["next_market_value_eur"]
    / df["current_market_value_eur"]
)

df["breakout"] = (
    df["breakout_ratio"] >= 2.0
).astype(int)

print(
    f"Overall breakout rate: "
    f"{df['breakout'].mean() * 100:.2f}%"
)


# ============================================================
# CLASSIFIER
# ============================================================

def run_classifier(features, label):

    print("\n" + "=" * 70)
    print(label)
    print("=" * 70)

    results = []

    for val_season in [2021, 2022, 2023]:

        train = df[
            df["season"] < val_season
        ].copy()

        val = df[
            df["season"] == val_season
        ].copy()

        X_train = train[features]
        X_val = val[features]

        y_train = train["breakout"]
        y_val = val["breakout"]

        imputer = SimpleImputer(
            strategy="median"
        )

        X_train = imputer.fit_transform(
            X_train
        )

        X_val = imputer.transform(
            X_val
        )

        model = RandomForestClassifier(
            n_estimators=500,
            max_features=0.5,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            X_train,
            y_train
        )

        probability = model.predict_proba(
            X_val
        )[:, 1]

        roc = roc_auc_score(
            y_val,
            probability
        )

        pr = average_precision_score(
            y_val,
            probability
        )

        # ----------------------------------------------------
        # Top-k ranking
        # ----------------------------------------------------

        ranking = val[
            [
                "player_name",
                "season",
                "breakout"
            ]
        ].copy()

        ranking["probability"] = probability

        ranking = ranking.sort_values(
            "probability",
            ascending=False
        )

        top10_hits = ranking.head(10)["breakout"].sum()
        top20_hits = ranking.head(20)["breakout"].sum()
        top50_hits = ranking.head(50)["breakout"].sum()

        total_breakouts = y_val.sum()

        top10_pct = (
            top10_hits / total_breakouts * 100
            if total_breakouts > 0
            else 0
        )

        top20_pct = (
            top20_hits / total_breakouts * 100
            if total_breakouts > 0
            else 0
        )

        results.append({
            "season": val_season,
            "roc_auc": roc,
            "pr_auc": pr,
            "top10_hits": top10_hits,
            "top20_hits": top20_hits,
            "top50_hits": top50_hits,
            "total_breakouts": total_breakouts
        })

        print(
            f"{val_season}: "
            f"ROC-AUC {roc:.4f} | "
            f"PR-AUC {pr:.4f} | "
            f"Top10 {top10_hits}/{total_breakouts} "
            f"({top10_pct:.1f}%) | "
            f"Top20 {top20_hits}/{total_breakouts} "
            f"({top20_pct:.1f}%) | "
            f"Top50 {top50_hits}/{total_breakouts}"
        )

    return pd.DataFrame(results)


# ============================================================
# BASE
# ============================================================

base_results = run_classifier(
    BASE_FEATURES,
    "BASE — 41 FEATURES"
)


# ============================================================
# MARKET
# ============================================================

market_results = run_classifier(
    BASE_FEATURES + MARKET_FEATURES,
    "MARKET — 41 + MARKET HISTORY + ACCELERATION"
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

print(
    f"BASE mean ROC-AUC:   "
    f"{base_results['roc_auc'].mean():.4f}"
)

print(
    f"MARKET mean ROC-AUC: "
    f"{market_results['roc_auc'].mean():.4f}"
)

print(
    f"\nBASE mean PR-AUC:    "
    f"{base_results['pr_auc'].mean():.4f}"
)

print(
    f"MARKET mean PR-AUC:  "
    f"{market_results['pr_auc'].mean():.4f}"
)

print("\nTop-20 breakout capture:")

for _, row in base_results.iterrows():
    season = int(row["season"])

    market_row = market_results[
        market_results["season"] == season
    ].iloc[0]

    print(
        f"{season}: "
        f"BASE {int(row['top20_hits'])}/"
        f"{int(row['total_breakouts'])}  |  "
        f"MARKET {int(market_row['top20_hits'])}/"
        f"{int(market_row['total_breakouts'])}"
    )

print("\nDone.")