import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# PATH
# ============================================================

ROOT = Path(
    f"{_REPO_ROOT}"
)

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "training_matrix_per90_enriched.csv"
)


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT_FILE)

TARGET = "next_market_value_eur"
SPLIT = "dataset_split"


print("=" * 70)
print("PER-90 ENRICHED RANDOM FOREST")
print("=" * 70)

print(
    "Shape:",
    df.shape
)


# ============================================================
# SPLITS
# ============================================================

train = df[
    df[SPLIT] == "train"
].copy()

validation = df[
    df[SPLIT] == "validation"
].copy()

test = df[
    df[SPLIT] == "test"
].copy()


features = [
    col
    for col in df.columns
    if col not in [
        TARGET,
        SPLIT
    ]
]


X_train = train[features]
y_train = train[TARGET]

X_validation = validation[features]
y_validation = validation[TARGET]

X_test = test[features]
y_test = test[TARGET]


print(
    "\nTrain:",
    len(train)
)

print(
    "Validation:",
    len(validation)
)

print(
    "Test:",
    len(test)
)

print(
    "Features:",
    len(features)
)


# ============================================================
# BASELINE
# ============================================================

baseline_predictions = (
    X_test[
        "current_market_value_eur"
    ]
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)


print("\n" + "=" * 70)
print("CURRENT VALUE BASELINE")
print("=" * 70)

print(
    f"MAE:  €{baseline_mae:,.2f}"
)

print(
    f"RMSE: €{baseline_rmse:,.2f}"
)


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)

rf = RandomForestRegressor(
    n_estimators=500,
    max_features=1.0,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)


rf.fit(
    X_train,
    y_train
)


# ============================================================
# VALIDATION
# ============================================================

validation_predictions = rf.predict(
    X_validation
)

validation_mae = mean_absolute_error(
    y_validation,
    validation_predictions
)

validation_rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        validation_predictions
    )
)


print("\nVALIDATION")

print(
    f"MAE:  €{validation_mae:,.2f}"
)

print(
    f"RMSE: €{validation_rmse:,.2f}"
)


# ============================================================
# TEST
# ============================================================

test_predictions = rf.predict(
    X_test
)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        test_predictions
    )
)


print("\nTEST")

print(
    f"MAE:  €{test_mae:,.2f}"
)

print(
    f"RMSE: €{test_rmse:,.2f}"
)


# ============================================================
# COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("COMPARISON")
print("=" * 70)

print(
    f"Current-value baseline: €{baseline_mae:,.2f}"
)

print(
    f"Previous enriched RF:   €8,268,604.18"
)

print(
    f"Per-90 enriched RF:     €{test_mae:,.2f}"
)


improvement_vs_baseline = (
    (
        baseline_mae
        - test_mae
    )
    / baseline_mae
    * 100
)


improvement_vs_previous = (
    (
        8_268_604.18
        - test_mae
    )
    / 8_268_604.18
    * 100
)


print(
    f"\nImprovement vs baseline: "
    f"{improvement_vs_baseline:+.2f}%"
)

print(
    f"Change vs previous RF: "
    f"{improvement_vs_previous:+.2f}%"
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": features,
    "importance": rf.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)


print("\n" + "=" * 70)
print("TOP 30 FEATURES")
print("=" * 70)

print(
    importance.head(30).to_string(
        index=False
    )
)


# ============================================================
# PER-90 FEATURE IMPORTANCE
# ============================================================

per90_importance = importance[
    importance["feature"].str.endswith(
        "_per90"
    )
]


print("\n" + "=" * 70)
print("TOP PER-90 FEATURES")
print("=" * 70)

print(
    per90_importance.head(30).to_string(
        index=False
    )
)