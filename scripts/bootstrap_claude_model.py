import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer


# ============================================================
# SETTINGS
# ============================================================

N_BOOTSTRAPS = 2000
RANDOM_SEED = 42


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
print("PAIRED BOOTSTRAP UNCERTAINTY ANALYSIS")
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

X_train = train_val_df[feature_cols]
X_test = test_df[feature_cols]

y_train = train_val_df["log_value_change"]


# ============================================================
# IMPUTATION
# ============================================================

imputer = SimpleImputer(strategy="median")

X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\nTraining final model...")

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
# PREDICTIONS
# ============================================================

predicted_log_change = model.predict(X_test_imp)

current_value = test_df[
    "current_market_value_eur"
].values

actual_value = test_df[
    "next_market_value_eur"
].values

predicted_value = (
    current_value
    * np.exp(predicted_log_change)
)

baseline_value = current_value


# ============================================================
# PER-PLAYER ERRORS
# ============================================================

model_errors = np.abs(
    actual_value - predicted_value
)

baseline_errors = np.abs(
    actual_value - baseline_value
)

# Positive means our model has lower error
paired_improvement = (
    baseline_errors - model_errors
)


# ============================================================
# ORIGINAL TEST MAE
# ============================================================

model_mae = model_errors.mean()
baseline_mae = baseline_errors.mean()

print("\n" + "=" * 70)
print("ORIGINAL TEST RESULTS")
print("=" * 70)

print(f"Model MAE:    €{model_mae:,.0f}")
print(f"Baseline MAE: €{baseline_mae:,.0f}")

print(
    f"Improvement:  "
    f"{(baseline_mae - model_mae) / baseline_mae * 100:.2f}%"
)


# ============================================================
# PAIRED BOOTSTRAP
# ============================================================

print("\n" + "=" * 70)
print("RUNNING PAIRED BOOTSTRAP")
print("=" * 70)

rng = np.random.default_rng(RANDOM_SEED)

n_test = len(test_df)

model_maes = np.empty(N_BOOTSTRAPS)
baseline_maes = np.empty(N_BOOTSTRAPS)
improvements = np.empty(N_BOOTSTRAPS)

for i in range(N_BOOTSTRAPS):

    # Same sampled players for both models.
    indices = rng.integers(
        0,
        n_test,
        size=n_test
    )

    sampled_model_errors = model_errors[indices]
    sampled_baseline_errors = baseline_errors[indices]

    model_maes[i] = (
        sampled_model_errors.mean()
    )

    baseline_maes[i] = (
        sampled_baseline_errors.mean()
    )

    improvements[i] = (
        sampled_baseline_errors.mean()
        - sampled_model_errors.mean()
    )


# ============================================================
# CONFIDENCE INTERVALS
# ============================================================

model_ci = np.percentile(
    model_maes,
    [2.5, 97.5]
)

baseline_ci = np.percentile(
    baseline_maes,
    [2.5, 97.5]
)

improvement_ci = np.percentile(
    improvements,
    [2.5, 97.5]
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BOOTSTRAP RESULTS")
print("=" * 70)

print(
    f"\nModel MAE:"
    f"\n  Point estimate: €{model_mae:,.0f}"
    f"\n  95% CI:         €{model_ci[0]:,.0f}"
    f" → €{model_ci[1]:,.0f}"
)

print(
    f"\nBaseline MAE:"
    f"\n  Point estimate: €{baseline_mae:,.0f}"
    f"\n  95% CI:         €{baseline_ci[0]:,.0f}"
    f" → €{baseline_ci[1]:,.0f}"
)

print(
    f"\nPaired MAE improvement:"
    f"\n  Point estimate: €{paired_improvement.mean():,.0f}"
    f"\n  95% CI:         €{improvement_ci[0]:,.0f}"
    f" → €{improvement_ci[1]:,.0f}"
)


# ============================================================
# PAIRED IMPROVEMENT PERCENTAGE
# ============================================================

improvement_pct = (
    paired_improvement
    / baseline_errors
    * 100
)

improvement_pct = improvement_pct[
    np.isfinite(improvement_pct)
]

pct_ci = np.percentile(
    improvement_pct,
    [2.5, 97.5]
)

print(
    f"\nPer-player improvement percentage:"
    f"\n  Median:    {np.median(improvement_pct):.2f}%"
    f"\n  95% range: {pct_ci[0]:.2f}%"
    f" → {pct_ci[1]:.2f}%"
)


# ============================================================
# CHECK HOW OFTEN MODEL BEATS BASELINE
# ============================================================

bootstrap_model_better = (
    improvements > 0
).mean()

print(
    f"\nBootstrap samples where model beats baseline:"
    f" {bootstrap_model_better * 100:.2f}%"
)


print("\n" + "=" * 70)
print("BOOTSTRAP COMPLETE")
print("=" * 70)