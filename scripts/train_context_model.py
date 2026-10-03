import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "claude_style_features_context.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("CONTEXT-FEATURE EXPERIMENT")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Dataset shape: {df.shape}")


# ============================================================
# SPLIT
# ============================================================

train_df = df[df["season"].isin([2020, 2021, 2022])].copy()
val_df = df[df["season"] == 2023].copy()
test_df = df[df["season"] == 2024].copy()

print("\nChronological split:")
print(f"Train:      {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test:       {len(test_df)}")


# ============================================================
# FEATURES
# ============================================================

# Original 38 Claude-style features
base_features = [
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
]


# Only the 3 features we want to test
context_features = [
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


feature_cols = base_features + context_features

print(f"\nBase features:    {len(base_features)}")
print(f"Context features: {len(context_features)}")
print(f"Total features:   {len(feature_cols)}")

print("\nAdded features:")
for feature in context_features:
    print(" -", feature)


# ============================================================
# TARGET
# ============================================================

X_train = train_df[feature_cols]
X_val = val_df[feature_cols]
X_test = test_df[feature_cols]

y_train = train_df["log_value_change"]
y_val = val_df["log_value_change"]
y_test = test_df["log_value_change"]


# ============================================================
# IMPUTATION
# ============================================================

print("\nImputing using TRAINING medians only...")

imputer = SimpleImputer(strategy="median")

X_train_imp = imputer.fit_transform(X_train)
X_val_imp = imputer.transform(X_val)
X_test_imp = imputer.transform(X_test)


# ============================================================
# HELPER
# ============================================================

def evaluate(model, X, original_df):

    predicted_log_change = model.predict(X)

    current_value = (
        original_df["current_market_value_eur"]
        .values
    )

    actual_value = (
        original_df["next_market_value_eur"]
        .values
    )

    predicted_value = (
        current_value
        * np.exp(predicted_log_change)
    )

    mae = mean_absolute_error(
        actual_value,
        predicted_value
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            predicted_value
        )
    )

    return mae, rmse


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

model = RandomForestRegressor(
    n_estimators=500,
    max_features=0.5,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1,
)

model.fit(
    X_train_imp,
    y_train
)


# ============================================================
# VALIDATION
# ============================================================

val_mae, val_rmse = evaluate(
    model,
    X_val_imp,
    val_df
)


print("\nValidation:")
print(f"MAE:  €{val_mae:,.0f}")
print(f"RMSE: €{val_rmse:,.0f}")


# ============================================================
# REFIT TRAIN + VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("REFITTING ON TRAIN + VALIDATION")
print("=" * 70)

train_val_df = pd.concat(
    [train_df, val_df],
    ignore_index=True
)

X_train_val = train_val_df[feature_cols]
y_train_val = train_val_df["log_value_change"]

final_imputer = SimpleImputer(
    strategy="median"
)

X_train_val_imp = final_imputer.fit_transform(
    X_train_val
)

X_test_final_imp = final_imputer.transform(
    test_df[feature_cols]
)


final_model = RandomForestRegressor(
    n_estimators=500,
    max_features=0.5,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1,
)

final_model.fit(
    X_train_val_imp,
    y_train_val
)


# ============================================================
# TEST
# ============================================================

test_mae, test_rmse = evaluate(
    final_model,
    X_test_final_imp,
    test_df
)


# ============================================================
# BASELINE
# ============================================================

baseline_pred = (
    test_df["current_market_value_eur"]
    .values
)

actual = (
    test_df["next_market_value_eur"]
    .values
)

baseline_mae = mean_absolute_error(
    actual,
    baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        actual,
        baseline_pred
    )
)


# ============================================================
# COMPARE
# ============================================================

improvement_vs_baseline = (
    (baseline_mae - test_mae)
    / baseline_mae
    * 100
)

claude_benchmark = 7_219_095

change_vs_claude = (
    (claude_benchmark - test_mae)
    / claude_benchmark
    * 100
)


print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"\nCurrent-value baseline:"
    f"\n  MAE:  €{baseline_mae:,.0f}"
    f"\n  RMSE: €{baseline_rmse:,.0f}"
)

print(
    f"\nClaude 38-feature benchmark:"
    f"\n  MAE: €{claude_benchmark:,.0f}"
)

print(
    f"\nContext-feature model:"
    f"\n  MAE:  €{test_mae:,.0f}"
    f"\n  RMSE: €{test_rmse:,.0f}"
)

print(
    f"\nImprovement vs baseline:"
    f" {improvement_vs_baseline:.2f}%"
)

print(
    f"\nChange vs Claude benchmark:"
    f" {change_vs_claude:+.2f}%"
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": feature_cols,
    "importance": final_model.feature_importances_,
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\n" + "=" * 70)
print("TOP 20 FEATURES")
print("=" * 70)

print(
    importance
    .head(20)
    .to_string(index=False)
)


print("\n" + "=" * 70)
print("CONTEXT EXPERIMENT COMPLETE")
print("=" * 70)