"""
FINAL LOCKED 2024 EVALUATION - run once.

Uses the exact official configuration from scripts/generate_locked_rf_predictions.py
(read from that file, not re-typed): its DATA_PATH dataset, its 60 features, its
target, its median imputation (fit on training rows only) and its RandomForestRegressor
settings.

  train: seasons 2020-2023      test: season 2024

The 2024 target is used only to score predictions after the model is fitted.
The empirical forecast range is the one already calibrated on 2021-2023
(data/processed/prediction_interval_results.csv); it is applied unchanged and its
2024 coverage is reported.

Refuses to run if the output already exists (pass --i-understand-this-reruns-the-final-test
to override deliberately).
"""
import argparse
import ast
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SCRIPT = ROOT / "scripts" / "generate_locked_rf_predictions.py"
INTERVALS = ROOT / "data" / "processed" / "prediction_interval_results.csv"
OUT_PRED = ROOT / "data" / "processed" / "final_2024_evaluation_predictions.csv"
OUT_METRICS = ROOT / "data" / "processed" / "final_2024_evaluation_metrics.csv"
OUT_REPORT = ROOT / "reports" / "final_2024_evaluation.md"

TRAIN_SEASONS = [2020, 2021, 2022, 2023]
TEST_SEASON = 2024
TARGET = "log_value_change"


def official_config():
    tree = ast.parse(OFFICIAL_SCRIPT.read_text(encoding="utf-8"))
    lists, consts, rf_kwargs, data_file = {}, {}, None, None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if isinstance(node.value, ast.List) and name in ("BASE_FEATURES", "MARKET_FEATURES"):
                lists[name] = [ast.literal_eval(e) for e in node.value.elts]
            elif name in ("RANDOM_STATE", "TARGET"):
                consts[name] = ast.literal_eval(node.value)
            elif name == "DATA_PATH":   # os.path.join(ROOT, "data", "processed", "<file>")
                data_file = [ast.literal_eval(a) for a in node.value.args[1:]]
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "RandomForestRegressor":
            rf_kwargs = {k.arg: (consts.get(k.value.id) if isinstance(k.value, ast.Name)
                                 else ast.literal_eval(k.value)) for k in node.keywords}
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "SimpleImputer":
            imputer_kwargs = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    features = lists["BASE_FEATURES"] + lists["MARKET_FEATURES"]
    assert len(features) == 60 and consts["TARGET"] == TARGET
    return ROOT.joinpath(*data_file), features, rf_kwargs, imputer_kwargs


def eur(x):
    return f"€{x:,.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-understand-this-reruns-the-final-test", action="store_true", dest="force")
    if OUT_PRED.exists() and not ap.parse_args().force:
        raise SystemExit(f"{OUT_PRED.name} already exists: the final 2024 test has been run. Not re-running.")

    data_path, features, rf_kwargs, imputer_kwargs = official_config()
    df = pd.read_csv(data_path)
    train = df[df["season"].isin(TRAIN_SEASONS)].copy()
    test = df[df["season"] == TEST_SEASON].copy()
    assert train["season"].max() < TEST_SEASON and len(test) > 0
    assert not set(train.index) & set(test.index)

    # ---- fit on 2020-2023 only (exact official preprocessing and model) ----
    imputer = SimpleImputer(**imputer_kwargs)
    x_train = imputer.fit_transform(train[features])
    x_test = imputer.transform(test[features])
    assert x_train.shape[1] == x_test.shape[1] == 60
    model = RandomForestRegressor(**rf_kwargs).fit(x_train, train[TARGET])
    pred_log = model.predict(x_test)

    # ---- score on 2024 ----
    cur = test["current_market_value_eur"].to_numpy()
    actual = test["next_market_value_eur"].to_numpy()
    pred = cur * np.exp(pred_log)
    p = pd.DataFrame({
        "season": TEST_SEASON,
        "player": test["player_name"].to_numpy(),
        "age": test["age"].to_numpy(),
        "position": test["position"].to_numpy(),
        "minutes_played": test["minutes_played"].to_numpy(),
        "current_market_value_eur": cur,
        "actual_next_market_value_eur": actual,
        "predicted_log_change": pred_log,
        "predicted_next_market_value_eur": pred,
    })
    p["prediction_error_eur"] = p["actual_next_market_value_eur"] - p["predicted_next_market_value_eur"]
    p["absolute_error_eur"] = p["prediction_error_eur"].abs()
    p["percentage_error"] = p["prediction_error_eur"] / p["actual_next_market_value_eur"] * 100
    p["naive_absolute_error_eur"] = (p["actual_next_market_value_eur"] - p["current_market_value_eur"]).abs()

    # ---- forecast ranges calibrated on 2021-2023, applied unchanged ----
    iv = pd.read_csv(INTERVALS).set_index(["interval_type", "coverage_level"])
    coverage = {}
    for kind in ["absolute", "relative"]:
        for level in [0.8, 0.9]:
            lo, hi = iv.loc[(kind, level), ["lower_error", "upper_error"]]
            # same construction as scripts/build_prediction_intervals.py
            if kind == "absolute":
                low, up = np.maximum(0, pred + lo), np.maximum(0, pred + hi)
            else:
                low, up = np.maximum(0, pred * (1 + lo)), pred * (1 + hi)
            col = f"{kind}_{int(level * 100)}"
            p[f"{col}_lower"], p[f"{col}_upper"] = low, up
            inside = (actual >= low) & (actual <= up)
            coverage[col] = inside.mean() * 100
            coverage[col + "_by_value"] = inside

    mae, naive = p["absolute_error_eur"].mean(), p["naive_absolute_error_eur"].mean()
    rmse = np.sqrt((p["prediction_error_eur"] ** 2).mean())
    naive_rmse = np.sqrt(((actual - cur) ** 2).mean())
    m = {
        "train_seasons": "2020-2023", "test_season": TEST_SEASON,
        "train_rows": len(train), "predictions": len(p),
        "mae_eur": mae, "rmse_eur": rmse, "naive_mae_eur": naive, "naive_rmse_eur": naive_rmse,
        "mae_improvement_pct": (1 - mae / naive) * 100,
        "rmse_improvement_pct": (1 - rmse / naive_rmse) * 100,
        "median_ae_eur": p["absolute_error_eur"].median(),
        "naive_median_ae_eur": p["naive_absolute_error_eur"].median(),
        "share_rows_model_beats_naive_pct": (p["absolute_error_eur"] < p["naive_absolute_error_eur"]).mean() * 100,
        **{f"coverage_{k}_pct": v for k, v in coverage.items() if not k.endswith("_by_value")},
        "dataset": data_path.name, "features": len(features),
        "scikit_learn": sklearn.__version__, "platform": platform.system(),
    }
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    p.sort_values("absolute_error_eur", ascending=False).to_csv(OUT_PRED, index=False)
    pd.Series(m).to_csv(OUT_METRICS, header=["value"])

    # ---- report ----
    p["age_band"] = pd.cut(p["age"], [0, 20, 23, 26, 30, 99], right=False,
                           labels=["<20", "20-22", "23-25", "26-29", "30+"])
    p["value_band"] = pd.cut(p["current_market_value_eur"], [0, 1e6, 5e6, 10e6, 25e6, 50e6, 1e13],
                             right=False, labels=["<€1M", "€1-5M", "€5-10M", "€10-25M", "€25-50M", "€50M+"])
    p["cov80_rel"] = coverage["relative_80_by_value"]
    p["cov80_abs"] = coverage["absolute_80_by_value"]

    def seg(by):
        g = p.groupby(by, observed=True)
        t = pd.DataFrame({"rows": g.size(), "mae": g["absolute_error_eur"].mean(),
                          "naive": g["naive_absolute_error_eur"].mean(),
                          "cov_abs": g["cov80_abs"].mean() * 100, "cov_rel": g["cov80_rel"].mean() * 100})
        rows = [f"| {k} | {r.rows} | {eur(r.mae)} | {eur(r.naive)} | {(1 - r.mae / r.naive) * 100:+.1f}% "
                f"| {r.cov_abs:.0f}% | {r.cov_rel:.0f}% |" for k, r in t.iterrows()]
        return [f"| {by.replace('_', ' ').title()} | Rows | MAE | Naive MAE | Improvement | 80% abs coverage | 80% rel coverage |",
                "|---|---|---|---|---|---|---|"] + rows

    q = p["absolute_error_eur"].quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    top = p.sort_values("absolute_error_eur", ascending=False).head(15)
    L = ["# Final locked evaluation: 2024", "",
         f"Train 2020-2023 ({len(train)} rows) → test 2024 ({len(p)} rows). Dataset `{data_path.name}`; "
         f"60 features; median imputation fit on training rows; "
         f"`RandomForestRegressor({', '.join(f'{k}={v}' for k, v in rf_kwargs.items())})`; "
         f"scikit-learn {sklearn.__version__}. Run once; not used for model selection.", "",
         "## Headline", "",
         "| Metric | Model | Naive (next = current) | Improvement |", "|---|---|---|---|",
         f"| MAE | {eur(mae)} | {eur(naive)} | {m['mae_improvement_pct']:.2f}% |",
         f"| RMSE | {eur(rmse)} | {eur(naive_rmse)} | {m['rmse_improvement_pct']:.2f}% |",
         f"| Median absolute error | {eur(m['median_ae_eur'])} | {eur(m['naive_median_ae_eur'])} | "
         f"{(1 - m['median_ae_eur'] / m['naive_median_ae_eur']) * 100:.2f}% |", "",
         f"Predictions: **{len(p)}**. Model closer than naive on {m['share_rows_model_beats_naive_pct']:.1f}% of players.", "",
         "## Empirical forecast range on 2024 (calibrated on 2021-2023, applied unchanged)", "",
         "| Range | Nominal | 2024 coverage |", "|---|---|---|",
         f"| Absolute-error range | 80% | {coverage['absolute_80']:.1f}% |",
         f"| Absolute-error range | 90% | {coverage['absolute_90']:.1f}% |",
         f"| Relative (value-scaled) range | 80% | {coverage['relative_80']:.1f}% |",
         f"| Relative (value-scaled) range | 90% | {coverage['relative_90']:.1f}% |", "",
         "## Error distribution", "",
         "| Percentile of absolute error | 25th | 50th | 75th | 90th | 95th | 99th |", "|---|---|---|---|---|---|---|",
         "| € | " + " | ".join(eur(v) for v in q.values) + " |", ""]
    L += seg("age_band") + [""] + seg("value_band") + [""] + seg("position") + [""]
    L += ["## Largest errors", "",
          "| Player | Age | Position | Current | Actual next | Predicted | Abs. error |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r.player} | {r.age:.0f} | {r.position} | {eur(r.current_market_value_eur)} | "
          f"{eur(r.actual_next_market_value_eur)} | {eur(r.predicted_next_market_value_eur)} | {eur(r.absolute_error_eur)} |"
          for r in top.itertuples()]
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
