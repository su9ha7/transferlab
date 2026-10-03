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
    / "training_matrix_position_enriched.csv"
)


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT_FILE)

TARGET = "next_market_value_eur"
SPLIT = "dataset_split"


# ============================================================
# SPLITS
# ============================================================

train = df[df[SPLIT] == "train"].copy()
validation = df[df[SPLIT] == "validation"].copy()
test = df[df[SPLIT] == "test"].copy()


features = [
    c for c in df.columns
    if c not in [
        TARGET,
        SPLIT
    ]
]


X_train = train[features]
y_train = train[TARGET]

X_val = validation[features]
y_val = validation[TARGET]

X_test = test[features]
y_test = test[TARGET]


print("=" * 70)
print("POSITION-ENRICHED RANDOM FOREST")
print("=" * 70)

print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))
print("Features:", len(features))


# ============================================================
# BASELINE
# ============================================================

baseline_pred = (
    X_test["current_market_value_eur"]
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_pred
    )
)

print("\nCURRENT VALUE BASELINE")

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

    # IMPORTANT:
    # Give every split access to all features.
    max_features=1.0,

    # Same behaviour as standard RF.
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

val_pred = rf.predict(
    X_val
)

val_mae = mean_absolute_error(
    y_val,
    val_pred
)

val_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        val_pred
    )
)


print("\nVALIDATION")

print(
    f"MAE:  €{val_mae:,.2f}"
)

print(
    f"RMSE: €{val_rmse:,.2f}"
)


# ============================================================
# TEST
# ============================================================

test_pred = rf.predict(
    X_test
)

test_mae = mean_absolute_error(
    y_test,
    test_pred
)

test_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        test_pred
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
    f"Baseline MAE:     €{baseline_mae:,.2f}"
)

print(
    f"Enriched RF MAE:  €{test_mae:,.2f}"
)

difference = (
    test_mae - baseline_mae
)

percentage = (
    difference
    / baseline_mae
    * 100
)

print(
    f"Difference:        €{difference:,.2f}"
)

print(
    f"Change:            {percentage:+.2f}%"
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
# PL STATS IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("TOP PL STATS FEATURES")
print("=" * 70)

pl_importance = importance[
    importance["feature"].str.startswith(
        "pl_"
    )
]

print(
    pl_importance.head(25).to_string(
        index=False
    )
)