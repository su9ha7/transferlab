import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]  # project root, derived from this file's location


# ============================================================
# CONFIG
# ============================================================

DATA_PATH = (
    f"{_REPO_ROOT}/data/processed"
    "/claude_style_features_context.csv"
)

# Same 41-feature regression set
REGRESSION_FEATURES = [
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


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 75)
print("RF + BREAKOUT PROBABILITY")
print("=" * 75)

print("Dataset:", df.shape)


# ============================================================
# TARGET
# ============================================================

df["log_value_change"] = np.log(
    df["next_market_value_eur"] /
    df["current_market_value_eur"]
)

# Breakout target
df["breakout_ratio"] = (
    df["next_market_value_eur"] /
    df["current_market_value_eur"]
)

df["breakout"] = (
    df["breakout_ratio"] >= 2.0
).astype(int)

# Only rows with valid regression target
df = df[
    df["next_market_value_eur"].notna()
    & df["current_market_value_eur"].notna()
    & (df["current_market_value_eur"] > 0)
].copy()


# ============================================================
# 450-MINUTE RULE
# ============================================================

per90_features = [
    c for c in REGRESSION_FEATURES
    if "_per_90" in c
]

low_minutes = df["minutes_played"] < 450

df.loc[low_minutes, per90_features] = np.nan


# ============================================================
# FOLDS
# ============================================================

folds = [
    ([2020], 2021),
    ([2020, 2021], 2022),
    ([2020, 2021, 2022], 2023),
]


# ============================================================
# STORAGE
# ============================================================

results = []

predictions = []


# ============================================================
# ROLLING VALIDATION
# ============================================================

for train_years, val_year in folds:

    print("\n" + "=" * 75)
    print(f"FOLD: train {train_years} -> validate {val_year}")
    print("=" * 75)

    train = df[df["season"].isin(train_years)].copy()
    val = df[df["season"] == val_year].copy()

    # --------------------------------------------------------
    # REGRESSION TARGET
    # --------------------------------------------------------

    y_train_reg = train["log_value_change"]
    y_val_reg = val["log_value_change"]

    # ========================================================
    # BREAKOUT CLASSIFIER
    # ========================================================

    X_train_cls = train[REGRESSION_FEATURES].copy()
    X_val_cls = val[REGRESSION_FEATURES].copy()

    y_train_cls = train["breakout"]

    # Training-only median imputation
    cls_medians = X_train_cls.median()

    X_train_cls = X_train_cls.fillna(cls_medians)
    X_val_cls = X_val_cls.fillna(cls_medians)

    classifier = RandomForestClassifier(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    classifier.fit(
        X_train_cls,
        y_train_cls
    )

    # IMPORTANT:
    # These probabilities are generated by a classifier
    # that has NEVER seen the validation season.
    breakout_probability = classifier.predict_proba(
        X_val_cls
    )[:, 1]

    # --------------------------------------------------------
    # Also create training breakout probabilities.
    #
    # These are NOT used for the final ablation because
    # in-sample probabilities would be optimistic.
    #
    # Instead, we create an OOF probability for training data.
    # --------------------------------------------------------

    # 5-fold chronological-ish OOF inside training data.
    # We use shuffled=False style folds manually by season.
    #
    # For each training season, train on the other available
    # training seasons. If only one season exists, use the
    # classifier's fitted probability for that season.
    #
    # This keeps the feature from being trivially in-sample.
    # --------------------------------------------------------

    train_breakout_prob = np.zeros(len(train))

    train_indices = train.index

    for inner_year in train_years:

        inner_val_mask = train["season"] == inner_year
        inner_train_mask = ~inner_val_mask

        # If there is only one historical season,
        # there is no earlier season to train on.
        if inner_train_mask.sum() == 0:

            # For the 2021 fold, this is unavoidable.
            # Use the global historical breakout rate.
            train_breakout_prob[inner_val_mask.to_numpy()] = (
                y_train_cls.mean()
            )

            continue

        inner_train = train.loc[inner_train_mask]
        inner_val = train.loc[inner_val_mask]

        X_inner_train = inner_train[
            REGRESSION_FEATURES
        ].copy()

        X_inner_val = inner_val[
            REGRESSION_FEATURES
        ].copy()

        y_inner = inner_train["breakout"]

        inner_medians = X_inner_train.median()

        X_inner_train = X_inner_train.fillna(
            inner_medians
        )

        X_inner_val = X_inner_val.fillna(
            inner_medians
        )

        inner_classifier = RandomForestClassifier(
            n_estimators=500,
            max_features=0.5,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        inner_classifier.fit(
            X_inner_train,
            y_inner
        )

        train_breakout_prob[
            inner_val_mask.to_numpy()
        ] = inner_classifier.predict_proba(
            X_inner_val
        )[:, 1]

    train = train.copy()

    train["breakout_probability"] = (
        train_breakout_prob
    )

    val = val.copy()

    val["breakout_probability"] = (
        breakout_probability
    )


    # ========================================================
    # REGRESSION A: BASELINE 41 FEATURES
    # ========================================================

    X_train_base = train[
        REGRESSION_FEATURES
    ].copy()

    X_val_base = val[
        REGRESSION_FEATURES
    ].copy()

    reg_medians = X_train_base.median()

    X_train_base = X_train_base.fillna(
        reg_medians
    )

    X_val_base = X_val_base.fillna(
        reg_medians
    )

    base_model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    base_model.fit(
        X_train_base,
        y_train_reg
    )

    base_pred_log = base_model.predict(
        X_val_base
    )

    base_pred_value = (
        val["current_market_value_eur"].values
        * np.exp(base_pred_log)
    )

    actual_value = (
        val["next_market_value_eur"].values
    )

    base_mae = mean_absolute_error(
        actual_value,
        base_pred_value
    )

    base_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            base_pred_value
        )
    )


    # ========================================================
    # REGRESSION B: 41 FEATURES + BREAKOUT PROBABILITY
    # ========================================================

    EXTENDED_FEATURES = (
        REGRESSION_FEATURES +
        ["breakout_probability"]
    )

    X_train_ext = train[
        EXTENDED_FEATURES
    ].copy()

    X_val_ext = val[
        EXTENDED_FEATURES
    ].copy()

    # Training probability should already have no NaNs,
    # but fill defensively.
    ext_medians = X_train_ext.median()

    X_train_ext = X_train_ext.fillna(
        ext_medians
    )

    X_val_ext = X_val_ext.fillna(
        ext_medians
    )

    extended_model = RandomForestRegressor(
        n_estimators=500,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    extended_model.fit(
        X_train_ext,
        y_train_reg
    )

    ext_pred_log = extended_model.predict(
        X_val_ext
    )

    ext_pred_value = (
        val["current_market_value_eur"].values
        * np.exp(ext_pred_log)
    )

    ext_mae = mean_absolute_error(
        actual_value,
        ext_pred_value
    )

    ext_rmse = np.sqrt(
        mean_squared_error(
            actual_value,
            ext_pred_value
        )
    )

    improvement = (
        (base_mae - ext_mae)
        / base_mae
        * 100
    )


    # ========================================================
    # OUTPUT
    # ========================================================

    print(f"\nBreakouts in validation: {val['breakout'].sum()}")

    print(
        f"Base RF MAE:     €{base_mae:,.0f}"
    )

    print(
        f"+ Breakout RF MAE: €{ext_mae:,.0f}"
    )

    print(
        f"Change:           {improvement:+.2f}%"
    )

    print(
        f"Base RF RMSE:     €{base_rmse:,.0f}"
    )

    print(
        f"+ Breakout RMSE:  €{ext_rmse:,.0f}"
    )


    # --------------------------------------------------------
    # Breakout-specific MAE
    # --------------------------------------------------------

    breakout_mask = (
        val["breakout"].values == 1
    )

    if breakout_mask.sum() > 0:

        base_breakout_mae = mean_absolute_error(
            actual_value[breakout_mask],
            base_pred_value[breakout_mask]
        )

        ext_breakout_mae = mean_absolute_error(
            actual_value[breakout_mask],
            ext_pred_value[breakout_mask]
        )

        print(
            f"\nBreakout MAE:"
        )

        print(
            f"Base:    €{base_breakout_mae:,.0f}"
        )

        print(
            f"Extended:€{ext_breakout_mae:,.0f}"
        )

    results.append({
        "season": val_year,
        "base_mae": base_mae,
        "extended_mae": ext_mae,
        "improvement_pct": improvement,
        "base_rmse": base_rmse,
        "extended_rmse": ext_rmse,
        "breakout_count": int(breakout_mask.sum()),
    })


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 75)
print("FINAL SUMMARY")
print("=" * 75)

print(
    results_df.to_string(index=False)
)

print("\nMean base MAE:")
print(
    f"€{results_df['base_mae'].mean():,.0f}"
)

print("\nMean extended MAE:")
print(
    f"€{results_df['extended_mae'].mean():,.0f}"
)

print("\nMean improvement:")
print(
    f"{results_df['improvement_pct'].mean():+.2f}%"
)

print("\n2024 TEST SET WAS NOT USED.")