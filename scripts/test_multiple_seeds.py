import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# PATH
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
print("MULTIPLE RANDOM SEED TEST")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)


# ============================================================
# SPLIT
# ============================================================

train_df = df[df["season"].isin([2020, 2021, 2022])].copy()
val_df = df[df["season"] == 2023].copy()
test_df = df[df["season"] == 2024].copy()

train_val_df = pd.concat(
    [train_df, val_df],
    ignore_index=True
)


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
    c for c in df.columns
    if c not in exclude_cols
]

X_train_val = train_val_df[feature_cols]
y_train_val = train_val_df["log_value_change"]

X_test = test_df[feature_cols]


# ============================================================
# IMPUTATION
# ============================================================

imputer = SimpleImputer(strategy="median")

X_train_val_imp = imputer.fit_transform(X_train_val)
X_test_imp = imputer.transform(X_test)


# ============================================================
# ACTUAL TEST VALUES
# ============================================================

current_value = test_df[
    "current_market_value_eur"
].values

actual_value = test_df[
    "next_market_value_eur"
].values


# ============================================================
# TEST SEEDS
# ============================================================

seeds = [42, 123, 456, 789, 2024]

results = []


# ============================================================
# TRAIN EACH SEED
# ============================================================

for seed in seeds:

    print("\n" + "-" * 70)
    print(f"Random seed: {seed}")

    model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(
        X_train_val_imp,
        y_train_val
    )

    predicted_log_change = model.predict(
        X_test_imp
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

    results.append({
        "seed": seed,
        "MAE": mae,
        "RMSE": rmse,
    })

    print(f"MAE:  €{mae:,.0f}")
    print(f"RMSE: €{rmse:,.0f}")


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

mean_mae = results_df["MAE"].mean()
std_mae = results_df["MAE"].std(ddof=1)

mean_rmse = results_df["RMSE"].mean()
std_rmse = results_df["RMSE"].std(ddof=1)


print("\n" + "=" * 70)
print("MULTIPLE-SEED SUMMARY")
print("=" * 70)

print("\nIndividual results:")
print(results_df.to_string(index=False))

print("\n" + "-" * 70)

print(
    f"Mean MAE:  €{mean_mae:,.0f}"
)

print(
    f"MAE std:   €{std_mae:,.0f}"
)

print(
    f"Mean RMSE: €{mean_rmse:,.0f}"
)

print(
    f"RMSE std:  €{std_rmse:,.0f}"
)

print(
    f"\nMAE range: "
    f"€{results_df['MAE'].min():,.0f}"
    f" → "
    f"€{results_df['MAE'].max():,.0f}"
)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)