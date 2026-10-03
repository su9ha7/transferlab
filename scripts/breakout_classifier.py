import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location

# ============================================================
# CONFIG
# ============================================================

DATA_PATH = (
    f"{_REPO_ROOT}/data/processed"
    "/claude_style_features_context.csv"
)

BREAKOUT_MULTIPLE = 2.0

# Same core feature philosophy as our RF model
FEATURES = [
    "current_market_value_eur",
    "age",
    "average_league_position",
    "minutes_played",
    "appearances",
    "assists_per_90",
    "expected_goals_per_90",
    "expected_assists_per_90",

    # Position
    "pos_Attack",
    "pos_Midfield",
    "pos_Defender",
    "pos_Goalkeeper",

    # Attack
    "attack_shots_per_90",
    "attack_shots_on_target_per_90",
    "attack_touches_box_per_90",
    "attack_successful_dribbles_per_90",
    "attack_unsuccessful_dribbles_per_90",

    # Midfield
    "midfield_key_passes_per_90",
    "midfield_through_balls_per_90",
    "midfield_passes_per_90",
    "midfield_recoveries_per_90",
    "midfield_tackles_won_per_90",
    "midfield_ground_duels_won_per_90",
    "midfield_ground_duels_per_90",

    # Defender
    "defender_tackles_won_per_90",
    "defender_interceptions_per_90",
    "defender_clearances_per_90",
    "defender_aerial_duels_won_per_90",
    "defender_aerial_duels_per_90",
    "defender_ground_duels_won_per_90",
    "defender_ground_duels_per_90",
    "defender_passes_per_90",

    # GK
    "goalkeeper_saves_per_90",
    "goalkeeper_goals_prevented_per_90",
    "goalkeeper_clean_sheet_pct",
    "goalkeeper_high_claims_per_90",
    "goalkeeper_punches_per_90",
    "goalkeeper_long_ball_accuracy",

    # Context
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]

# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("BREAKOUT CLASSIFIER")
print("=" * 70)

print("Dataset:", df.shape)

# ------------------------------------------------------------
# Target
# ------------------------------------------------------------

df["breakout_ratio"] = (
    df["next_market_value_eur"] /
    df["current_market_value_eur"]
)

df["breakout"] = (
    df["breakout_ratio"] >= BREAKOUT_MULTIPLE
).astype(int)

# Only rows with known next-season value
df = df[
    df["next_market_value_eur"].notna()
    & df["current_market_value_eur"].notna()
    & (df["current_market_value_eur"] > 0)
].copy()

print("\nBreakout threshold:", BREAKOUT_MULTIPLE, "x")

print(
    "Breakouts:",
    df["breakout"].sum(),
    "/",
    len(df),
    f"({df['breakout'].mean()*100:.2f}%)"
)

# ============================================================
# 450-MINUTE STABILITY RULE
# ============================================================

per90_features = [
    c for c in FEATURES
    if "_per_90" in c
]

low_minutes = df["minutes_played"] < 450

df.loc[low_minutes, per90_features] = np.nan

# ============================================================
# ROLLING VALIDATION
# ============================================================

folds = [
    (2020, 2021),
    (2020, 2021, 2022),
    (2020, 2021, 2022, 2023),
]

validation_years = [2021, 2022, 2023]

all_results = []

for train_years, val_year in zip(folds, validation_years):

    train = df[df["season"].isin(train_years)].copy()
    val = df[df["season"] == val_year].copy()

    X_train = train[FEATURES].copy()
    X_val = val[FEATURES].copy()

    y_train = train["breakout"]
    y_val = val["breakout"]

    # --------------------------------------------------------
    # Median imputation fitted ONLY on training data
    # --------------------------------------------------------

    medians = X_train.median()

    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)

    # --------------------------------------------------------
    # Class weighting
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    prob = model.predict_proba(X_val)[:, 1]
    pred = (prob >= 0.5).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    roc = roc_auc_score(y_val, prob)

    ap = average_precision_score(y_val, prob)

    precision = precision_score(
        y_val,
        pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        pred,
        zero_division=0
    )

    cm = confusion_matrix(y_val, pred)

    print("\n" + "-" * 70)
    print(f"VALIDATION YEAR: {val_year}")
    print("-" * 70)

    print("Train rows:", len(train))
    print("Validation rows:", len(val))

    print(
        "Breakouts:",
        int(y_val.sum()),
        f"({y_val.mean()*100:.2f}%)"
    )

    print(f"ROC-AUC:        {roc:.4f}")
    print(f"PR-AUC:         {ap:.4f}")
    print(f"Precision:      {precision:.4f}")
    print(f"Recall:         {recall:.4f}")
    print(f"F1:             {f1:.4f}")

    print("\nConfusion matrix:")
    print(cm)

    # --------------------------------------------------------
    # Top-k analysis
    # --------------------------------------------------------

    val_result = val[
        [
            "player_name",
            "season",
            "current_market_value_eur",
            "next_market_value_eur",
            "breakout_ratio",
            "breakout",
        ]
    ].copy()

    val_result["breakout_probability"] = prob

    val_result = val_result.sort_values(
        "breakout_probability",
        ascending=False
    )

    print("\nTop 10 predicted breakout candidates:")

    print(
        val_result.head(10).to_string(index=False)
    )

    # How many actual breakouts appear in top K?
    for k in [10, 20, 50]:

        top_k = val_result.head(
            min(k, len(val_result))
        )

        captured = top_k["breakout"].sum()

        total_breakouts = val_result["breakout"].sum()

        capture_rate = (
            captured / total_breakouts
            if total_breakouts > 0
            else np.nan
        )

        print(
            f"Top {k}: captured "
            f"{int(captured)}/{int(total_breakouts)} "
            f"({capture_rate*100:.1f}%)"
        )

    all_results.append({
        "season": val_year,
        "roc_auc": roc,
        "pr_auc": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "breakouts": int(y_val.sum()),
        "rows": len(val),
    })

# ============================================================
# SUMMARY
# ============================================================

results = pd.DataFrame(all_results)

print("\n" + "=" * 70)
print("ROLLING SUMMARY")
print("=" * 70)

print(results.to_string(index=False))

print("\nMean ROC-AUC:", results["roc_auc"].mean())
print("Mean PR-AUC:", results["pr_auc"].mean())
print("Mean F1:", results["f1"].mean())

print("\n2024 TEST SET WAS NOT USED.")