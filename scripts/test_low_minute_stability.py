import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# SETTINGS
# ============================================================

MIN_MINUTES = 450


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
print("LOW-MINUTE PER-90 STABILITY EXPERIMENT")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Dataset shape: {df.shape}")
print(f"Low-minute threshold: {MIN_MINUTES} minutes")


# ============================================================
# SPLIT
# ============================================================

train_df = df[df["season"].isin([2020, 2021, 2022])].copy()
val_df = df[df["season"] == 2023].copy()
test_df = df[df["season"] == 2024].copy()


# ============================================================
# FEATURES
# ============================================================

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

    # Context features
    "mv_change_1y_pct",
    "minutes_change_1y",
    "mv_pct_within_position_season",
]


# ============================================================
# IDENTIFY PER-90 FEATURES
# ============================================================

per90_features = [
    col
    for col in base_features
    if "_per_90" in col
]

print(f"\nTotal features: {len(base_features)}")
print(f"Per-90 features to stabilize: {len(per90_features)}")


# ============================================================
# APPLY LOW-MINUTE RULE
# ============================================================

def stabilize_per90(data):

    data = data.copy()

    low_minutes = (
        data["minutes_played"].notna()
        & (data["minutes_played"] < MIN_MINUTES)
    )

    print(
        f"Players below {MIN_MINUTES} minutes: "
        f"{low_minutes.sum()} / {len(data)}"
    )

    # Per-90 statistics become unavailable for
    # players below the stability threshold.
    data.loc[
        low_minutes,
        per90_features
    ] = np.nan

    return data


print("\nApplying stability rule...")

train_df = stabilize_per90(train_df)
val_df = stabilize_per90(val_df)
test_df = stabilize_per90(test_df)


# ============================================================
# TARGET
# ============================================================

X_train = train_df[base_features]
X_val = val_df[base_features]
X_test = test_df[base_features]

y_train = train_df["log_value_change"]
y_val = val_df["log_value_change"]


# ============================================================
# IMPUTATION
# ============================================================

print("\nImputing using training medians only...")

imputer = SimpleImputer(
    strategy="median"
)

X_train_imp = imputer.fit_transform(X_train)
X_val_imp = imputer.transform(X_val)


# ============================================================
# HELPER
# ============================================================

def evaluate(model, X, data):

    predicted_log_change = model.predict(X)

    current_value = (
        data["current_market_value_eur"]
        .values
    )

    actual_value = (
        data["next_market_value_eur"]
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
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION")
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

val_mae, val_rmse = evaluate(
    model,
    X_val_imp,
    val_df
)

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

X_train_val = train_val_df[base_features]
y_train_val = train_val_df["log_value_change"]

final_imputer = SimpleImputer(
    strategy="median"
)

X_train_val_imp = final_imputer.fit_transform(
    X_train_val
)

X_test_imp = final_imputer.transform(
    test_df[base_features]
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
    X_test_imp,
    test_df
)


# ============================================================
# BENCHMARK
# ============================================================

benchmark_mae = 7_047_727

improvement_vs_benchmark = (
    (benchmark_mae - test_mae)
    / benchmark_mae
    * 100
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"\nCurrent best benchmark:"
    f"\n  MAE: €{benchmark_mae:,.0f}"
)

print(
    f"\nLow-minute stability model:"
    f"\n  MAE:  €{test_mae:,.0f}"
    f"\n  RMSE: €{test_rmse:,.0f}"
)

print(
    f"\nChange vs benchmark:"
    f" {improvement_vs_benchmark:+.2f}%"
)


# ============================================================
# VERDICT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT RESULT")
print("=" * 70)

if test_mae < benchmark_mae:
    print("LOW-MINUTE STABILIZATION IMPROVED THE MODEL.")
elif test_mae > benchmark_mae:
    print("LOW-MINUTE STABILIZATION DID NOT IMPROVE THE MODEL.")
else:
    print("NO CHANGE.")


print("=" * 70)
print("DONE")
print("=" * 70)