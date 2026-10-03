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
    / "claude_style_features.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("CLAUDE-STYLE LOG-RATIO RANDOM FOREST")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Dataset shape: {df.shape}")


# ============================================================
# SEASON SPLIT
# ============================================================

train_df = df[df["season"].isin([2020, 2021, 2022])].copy()
val_df = df[df["season"] == 2023].copy()
test_df = df[df["season"] == 2024].copy()

print("\nChronological split:")
print(f"Train:      {len(train_df)} rows")
print(f"Validation: {len(val_df)} rows")
print(f"Test:       {len(test_df)} rows")


# ============================================================
# FEATURES
# ============================================================

exclude_cols = [
    "player_name",
    "player",
    "season",
    "position",
    "next_market_value_eur",
    "log_value_change",
]

feature_cols = [
    col for col in df.columns
    if col not in exclude_cols
]

print(f"\nNumber of features: {len(feature_cols)}")


X_train = train_df[feature_cols].copy()
X_val = val_df[feature_cols].copy()
X_test = test_df[feature_cols].copy()

y_train = train_df["log_value_change"].copy()
y_val = val_df["log_value_change"].copy()
y_test = test_df["log_value_change"].copy()


# ============================================================
# IMPUTATION
# ============================================================

print("\nImputing missing values using TRAINING medians...")

imputer = SimpleImputer(strategy="median")

X_train_imp = imputer.fit_transform(X_train)
X_val_imp = imputer.transform(X_val)
X_test_imp = imputer.transform(X_test)


# ============================================================
# HELPER
# ============================================================

def evaluate_model(model, X, y_log, original_df):
    """
    Predict log-ratio, convert back to next market value,
    then calculate MAE/RMSE in euros.
    """

    predicted_log_change = model.predict(X)

    current_value = original_df["current_market_value_eur"].values

    predicted_value = (
        current_value
        * np.exp(predicted_log_change)
    )

    actual_value = original_df["next_market_value_eur"].values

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

    return mae, rmse, predicted_value


# ============================================================
# BASELINE
# ============================================================

baseline_pred = val_df["current_market_value_eur"].values
baseline_actual = val_df["next_market_value_eur"].values

baseline_val_mae = mean_absolute_error(
    baseline_actual,
    baseline_pred
)

baseline_val_rmse = np.sqrt(
    mean_squared_error(
        baseline_actual,
        baseline_pred
    )
)

print("\n" + "=" * 70)
print("VALIDATION BASELINE")
print("=" * 70)

print(f"Current-value MAE:  €{baseline_val_mae:,.0f}")
print(f"Current-value RMSE: €{baseline_val_rmse:,.0f}")


# ============================================================
# HYPERPARAMETER EXPERIMENT
# ============================================================

configs = [
    {
        "max_features": 0.3,
        "min_samples_leaf": 5,
    },
    {
        "max_features": 0.3,
        "min_samples_leaf": 10,
    },
    {
        "max_features": 0.5,
        "min_samples_leaf": 5,
    },
    {
        "max_features": 0.5,
        "min_samples_leaf": 10,
    },
]


results = []

print("\n" + "=" * 70)
print("VALIDATION EXPERIMENTS")
print("=" * 70)

for i, config in enumerate(configs, 1):

    print(
        f"\nExperiment {i}/{len(configs)}"
        f" | max_features={config['max_features']}"
        f" | min_samples_leaf={config['min_samples_leaf']}"
    )

    model = RandomForestRegressor(
        n_estimators=500,
        max_features=config["max_features"],
        min_samples_leaf=config["min_samples_leaf"],
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train_imp,
        y_train
    )

    mae, rmse, _ = evaluate_model(
        model,
        X_val_imp,
        y_val,
        val_df
    )

    improvement = (
        (baseline_val_mae - mae)
        / baseline_val_mae
        * 100
    )

    print(f"MAE:         €{mae:,.0f}")
    print(f"RMSE:        €{rmse:,.0f}")
    print(f"Improvement: {improvement:.2f}%")

    results.append({
        "config": config,
        "mae": mae,
        "rmse": rmse,
        "improvement": improvement,
    })


# ============================================================
# SELECT BEST CONFIG
# ============================================================

best_result = min(
    results,
    key=lambda x: x["mae"]
)

best_config = best_result["config"]

print("\n" + "=" * 70)
print("BEST VALIDATION CONFIG")
print("=" * 70)

print(best_config)
print(f"Validation MAE: €{best_result['mae']:,.0f}")
print(f"Validation RMSE: €{best_result['rmse']:,.0f}")
print(
    f"Validation improvement: "
    f"{best_result['improvement']:.2f}%"
)


# ============================================================
# REFIT ON TRAIN + VALIDATION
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

X_test_final = test_df[feature_cols]

# New imputer fitted ONLY on train + validation
final_imputer = SimpleImputer(strategy="median")

X_train_val_imp = final_imputer.fit_transform(
    X_train_val
)

X_test_final_imp = final_imputer.transform(
    X_test_final
)


final_model = RandomForestRegressor(
    n_estimators=500,
    max_features=best_config["max_features"],
    min_samples_leaf=best_config["min_samples_leaf"],
    random_state=42,
    n_jobs=-1,
)

final_model.fit(
    X_train_val_imp,
    y_train_val
)


# ============================================================
# FINAL TEST
# ============================================================

test_mae, test_rmse, test_predictions = evaluate_model(
    final_model,
    X_test_final_imp,
    y_test,
    test_df
)


# ============================================================
# CURRENT VALUE TEST BASELINE
# ============================================================

test_baseline_pred = (
    test_df["current_market_value_eur"].values
)

test_actual = (
    test_df["next_market_value_eur"].values
)

test_baseline_mae = mean_absolute_error(
    test_actual,
    test_baseline_pred
)

test_baseline_rmse = np.sqrt(
    mean_squared_error(
        test_actual,
        test_baseline_pred
    )
)


# ============================================================
# RESULTS
# ============================================================

improvement_vs_baseline = (
    (test_baseline_mae - test_mae)
    / test_baseline_mae
    * 100
)


print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"\nCurrent-value baseline:"
    f"\n  MAE:  €{test_baseline_mae:,.0f}"
    f"\n  RMSE: €{test_baseline_rmse:,.0f}"
)

print(
    f"\nClaude-style log-ratio RF:"
    f"\n  MAE:  €{test_mae:,.0f}"
    f"\n  RMSE: €{test_rmse:,.0f}"
)

print(
    f"\nImprovement vs current-value baseline:"
    f" {improvement_vs_baseline:.2f}%"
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
print("TOP 15 FEATURES")
print("=" * 70)

print(
    importance.head(15).to_string(
        index=False
    )
)


print("\n" + "=" * 70)
print("DONE")
print("=" * 70)