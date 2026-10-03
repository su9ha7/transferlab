"""
Compare the official dataset with the season-position-corrected dataset under the
IDENTICAL finalized methodology of scripts/generate_locked_rf_predictions.py:

  * features: BASE_FEATURES + MARKET_FEATURES read from that script (60)
  * target: log_value_change; forecast = current_value * exp(prediction)
  * folds: train season < v, validate season == v, for v in 2021, 2022, 2023
  * imputation: SimpleImputer(strategy="median", keep_empty_features=True) fit on train
  * model: RandomForestRegressor(n_estimators=500, max_features=0.5,
           min_samples_leaf=10, random_state=42, n_jobs=-1)

2024 rows are dropped at load time and asserted absent; nothing is evaluated on 2024.
Neither input dataset is modified.

Outputs:
  data/processed/rolling_predictions_season_position_2021_2023.csv   (corrected version)
  data/processed/rolling_predictions_original_rerun_2021_2023.csv    (original, re-run)
  reports/position_correction_comparison.md
  reports/position_correction_comparison_folds.csv
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
OFFICIAL_SCRIPT = ROOT / "scripts" / "generate_locked_rf_predictions.py"
DATASETS = {
    "original": PROCESSED / "market_acceleration_features_2020_2024.csv",
    "corrected": PROCESSED / "market_acceleration_features_2020_2024_season_position.csv",
}
# Pre-correction official predictions (archived) - used for the reproduction check
OFFICIAL_PREDICTIONS = PROCESSED / "archive" / "pre_position_correction" / "locked_rf_predictions_2021_2023.csv"
TARGET = "log_value_change"
VALIDATION_SEASONS = [2021, 2022, 2023]
LOCKED_SEASON = 2024
KEY = ["player_name", "season"]
N_BOOT = 2000


def official_config():
    """Read feature lists, RF params and seed from the official script (no execution)."""
    tree = ast.parse(OFFICIAL_SCRIPT.read_text(encoding="utf-8"))
    lists, consts, rf_kwargs = {}, {}, None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if isinstance(node.value, ast.List) and name in ("BASE_FEATURES", "MARKET_FEATURES"):
                lists[name] = [ast.literal_eval(e) for e in node.value.elts]
            elif name == "RANDOM_STATE":
                consts[name] = ast.literal_eval(node.value)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "RandomForestRegressor":
            rf_kwargs = {k.arg: (consts.get(k.value.id) if isinstance(k.value, ast.Name)
                                 else ast.literal_eval(k.value)) for k in node.keywords}
    features = lists["BASE_FEATURES"] + lists["MARKET_FEATURES"]
    assert len(features) == 60 and rf_kwargs is not None
    return features, rf_kwargs


def rolling_predictions(df, features, rf_kwargs):
    out = []
    for v in VALIDATION_SEASONS:
        train, valid = df[df["season"] < v], df[df["season"] == v]
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_train = imputer.fit_transform(train[features])
        x_valid = imputer.transform(valid[features])
        model = RandomForestRegressor(**rf_kwargs).fit(x_train, train[TARGET])
        pred_log = model.predict(x_valid)
        cur = valid["current_market_value_eur"].to_numpy()
        out.append(pd.DataFrame({
            "season": v,
            "player_name": valid["player_name"].to_numpy(),
            "position": valid["position"].to_numpy(),
            "age": valid["age"].to_numpy(),
            "current_market_value_eur": cur,
            "actual_next_market_value_eur": valid["next_market_value_eur"].to_numpy(),
            "predicted_log_change": pred_log,
            "predicted_next_market_value_eur": cur * np.exp(pred_log),
        }))
    p = pd.concat(out, ignore_index=True)
    p["prediction_error_eur"] = p["actual_next_market_value_eur"] - p["predicted_next_market_value_eur"]
    p["absolute_error_eur"] = p["prediction_error_eur"].abs()
    p["naive_absolute_error_eur"] = (p["actual_next_market_value_eur"] - p["current_market_value_eur"]).abs()
    p["log_abs_error"] = np.abs(np.log(p["actual_next_market_value_eur"] / p["current_market_value_eur"])
                                - p["predicted_log_change"])
    return p


def metrics(g):
    mae, naive = g["absolute_error_eur"].mean(), g["naive_absolute_error_eur"].mean()
    return pd.Series({
        "rows": len(g),
        "mae": mae,
        "naive_mae": naive,
        "improvement_pct": (1 - mae / naive) * 100,
        "rmse": np.sqrt((g["prediction_error_eur"] ** 2).mean()),
        "median_ae": g["absolute_error_eur"].median(),
        "log_mae": g["log_abs_error"].mean(),
    })


def player_bootstrap(a, b):
    """Mean-over-folds MAE(b) - MAE(a), resampling players. Negative = corrected better."""
    d = (b["absolute_error_eur"] - a["absolute_error_eur"]).to_numpy()
    seasons = a["season"].to_numpy()
    _, idx = np.unique(a["player_name"].to_numpy(), return_inverse=True)
    n_players = idx.max() + 1
    masks = [seasons == s for s in VALIDATION_SEASONS]
    point = np.mean([d[m].mean() for m in masks])
    rng = np.random.default_rng(42)
    stats = np.empty(N_BOOT)
    for i in range(N_BOOT):
        w = np.bincount(rng.integers(0, n_players, n_players), minlength=n_players)[idx]
        stats[i] = np.mean([(w[m] * d[m]).sum() / max(w[m].sum(), 1) for m in masks])
    return point, *np.percentile(stats, [2.5, 97.5])


def eur(x):
    return f"€{x:,.0f}"


def main():
    features, rf_kwargs = official_config()
    full = {k: pd.read_csv(p) for k, p in DATASETS.items()}
    data = {k: v[v["season"] != LOCKED_SEASON].reset_index(drop=True) for k, v in full.items()}
    for v in data.values():
        assert LOCKED_SEASON not in set(v["season"]), "2024 must not be used"
    assert (data["original"][KEY].values == data["corrected"][KEY].values).all(), "row order differs"

    preds = {k: rolling_predictions(v, features, rf_kwargs) for k, v in data.items()}

    # Reproduction check against the official prediction file
    off = pd.read_csv(OFFICIAL_PREDICTIONS)
    orig = preds["original"]
    repro = {}
    for s in VALIDATION_SEASONS:
        repro[s] = (orig.loc[orig.season == s, "absolute_error_eur"].mean(),
                    off.loc[off.season == s, "absolute_error_eur"].mean())
    reproduced = all(abs(a - b) < 1.0 for a, b in repro.values())
    # row-level check (official file is sorted differently and lacks names; compare sorted errors)
    row_match = all(np.allclose(np.sort(orig.loc[orig.season == s, "predicted_next_market_value_eur"]),
                                np.sort(off.loc[off.season == s, "predicted_next_market_value_eur"]))
                    for s in VALIDATION_SEASONS)

    preds["corrected"].to_csv(PROCESSED / "rolling_predictions_season_position_2021_2023.csv", index=False)
    preds["original"].to_csv(PROCESSED / "rolling_predictions_original_rerun_2021_2023.csv", index=False)

    # Fold metrics
    rows = []
    for name, p in preds.items():
        for s, g in p.groupby("season"):
            rows.append({"version": name, "season": s, **metrics(g)})
        rows.append({"version": name, "season": "pooled", **metrics(p)})
        fm = pd.DataFrame([r for r in rows if r["version"] == name and r["season"] != "pooled"])
        rows.append({"version": name, "season": "mean_of_folds",
                     **fm[["mae", "naive_mae", "rmse", "median_ae", "log_mae"]].mean().to_dict(),
                     "rows": fm["rows"].sum(),
                     "improvement_pct": (1 - fm["mae"].mean() / fm["naive_mae"].mean()) * 100})
    folds = pd.DataFrame(rows)
    folds.to_csv(REPORTS / "position_correction_comparison_folds.csv", index=False)

    # Changed rows and segment breakdowns
    o, c = full["original"], full["corrected"]
    changed_all = (o["position"] != c["position"])
    po, pc = preds["original"], preds["corrected"]
    changed_val = (po["position"] != pc["position"]).to_numpy()
    seg = []
    for label, mask in [("position changed", changed_val), ("position unchanged", ~changed_val)]:
        seg.append({"segment": label, "rows": int(mask.sum()),
                    "mae_original": po.loc[mask, "absolute_error_eur"].mean(),
                    "mae_corrected": pc.loc[mask, "absolute_error_eur"].mean()})
    for pos in ["Attack", "Midfield", "Defender", "Goalkeeper"]:
        m = (pc["position"] == pos).to_numpy()
        seg.append({"segment": f"corrected position = {pos}", "rows": int(m.sum()),
                    "mae_original": po.loc[m, "absolute_error_eur"].mean(),
                    "mae_corrected": pc.loc[m, "absolute_error_eur"].mean()})
    seg = pd.DataFrame(seg)
    seg["difference"] = seg["mae_corrected"] - seg["mae_original"]

    point, lo, hi = player_bootstrap(po, pc)
    pred_shift = (pc["predicted_next_market_value_eur"] - po["predicted_next_market_value_eur"]).abs()

    # Feature differences
    feat_changed = {f: int(((o[f] != c[f]) & ~(o[f].isna() & c[f].isna())).sum()) for f in features}
    feat_changed = {k: v for k, v in feat_changed.items() if v}
    extra_cols = sorted(set(c.columns) - set(o.columns))

    # ---------------- report
    def table(version):
        t = folds[folds.version == version].set_index("season")
        return t
    to, tc = table("original"), table("corrected")
    L = ["# Position correction: rolling-validation comparison", "",
         "Same methodology for both versions as `scripts/generate_locked_rf_predictions.py`: "
         f"60 features, `{TARGET}` target, folds 2021/2022/2023 (train on all earlier seasons), "
         "median imputation fit on the training fold (`keep_empty_features=True`), "
         f"`RandomForestRegressor({', '.join(f'{k}={v}' for k, v in rf_kwargs.items())})`. "
         "The official script does not apply the 450-minute rule, so neither version does here. "
         "**2024 was excluded at load time and not evaluated.**", "",
         "## Reproduction check (original dataset vs official prediction file)", "",
         "| Season | Re-run MAE | Official file MAE |", "|---|---|---|"]
    L += [f"| {s} | {eur(a)} | {eur(b)} |" for s, (a, b) in repro.items()]
    worst = max(abs(a / b - 1) for a, b in repro.values()) * 100
    import sklearn, platform
    env = f"scikit-learn {sklearn.__version__} on {platform.system()}"
    if reproduced:
        note = (f"Reproduced: **yes** - fold MAEs match the official file to the euro ({env}). "
                "Both versions below were run in this same environment.")
    else:
        note = (f"Reproduced: **no** (largest fold MAE gap {worst:.2f}%, {env}). Random-forest results differ "
                "across scikit-learn versions; both versions below were run in this same environment, so the "
                "comparison is like-for-like, but absolute numbers differ from the official file.")
    L += ["", note, "",
          "## 1. Dataset shapes", "",
          "| Version | Rows | Columns |", "|---|---|---|",
          f"| original | {o.shape[0]} | {o.shape[1]} |",
          f"| corrected | {c.shape[0]} | {c.shape[1]} |", "",
          f"Extra columns in corrected (traceability only, not model features): {', '.join(extra_cols)}.", "",
          "## 2. Feature differences (all seasons, 2020-2024)", "",
          f"{len(feat_changed)} of 60 model features differ in at least one row; "
          f"the other {60 - len(feat_changed)} are identical.", "",
          "| Feature | Rows changed |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(feat_changed.items(), key=lambda kv: -kv[1])]
    L += ["", "## 3. Changed player-seasons", "",
          f"- All seasons: **{int(changed_all.sum())}** of {len(o)} change position.",
          f"- In the 2021-2023 validation folds: **{int(changed_val.sum())}** of {len(po)}.",
          f"- In training-only season 2020: {int((changed_all & (o.season == 2020)).sum())}; "
          f"in locked 2024 (not evaluated): {int((changed_all & (o.season == 2024)).sum())}.", "",
          "## 4-6. Rolling validation results", "",
          "| Season | MAE original | MAE corrected | Difference | Naive MAE | Improvement vs naive (orig → corr) |",
          "|---|---|---|---|---|---|"]
    for s in VALIDATION_SEASONS + ["mean_of_folds", "pooled"]:
        a, b = to.loc[s], tc.loc[s]
        L.append(f"| {s} | {eur(a.mae)} | {eur(b.mae)} | {eur(b.mae - a.mae)} ({(b.mae / a.mae - 1) * 100:+.2f}%) "
                 f"| {eur(a.naive_mae)} | {a.improvement_pct:.2f}% → {b.improvement_pct:.2f}% |")
    L += ["", "Negative difference = corrected dataset has lower error.", "",
          "## 7. Other metrics", "",
          "| Season | RMSE original | RMSE corrected | Median AE original | Median AE corrected | Log-MAE original | Log-MAE corrected |",
          "|---|---|---|---|---|---|---|"]
    for s in VALIDATION_SEASONS + ["mean_of_folds"]:
        a, b = to.loc[s], tc.loc[s]
        L.append(f"| {s} | {eur(a.rmse)} | {eur(b.rmse)} | {eur(a.median_ae)} | {eur(b.median_ae)} "
                 f"| {a.log_mae:.4f} | {b.log_mae:.4f} |")
    L += ["", "**MAE by segment (validation rows, pooled 2021-2023):**", "",
          "| Segment | Rows | MAE original | MAE corrected | Difference |", "|---|---|---|---|---|"]
    L += [f"| {r.segment} | {r.rows} | {eur(r.mae_original)} | {eur(r.mae_corrected)} | {eur(r.difference)} |"
          for r in seg.itertuples()]
    L += ["", f"**Player-cluster bootstrap** of the mean-of-folds MAE difference (corrected − original, "
          f"{N_BOOT} resamples): {eur(point)}, 95% interval [{eur(lo)}, {eur(hi)}].", "",
          f"**Prediction movement:** median absolute change in a player's forecast {eur(pred_shift.median())}; "
          f"90th percentile {eur(pred_shift.quantile(0.9))}; "
          f"rows whose forecast moved by more than €1M: {int((pred_shift > 1e6).sum())} of {len(pred_shift)}.", "",
          "Context: the earlier seed-stability check (41-feature model) found mean MAE varying by about "
          "€30k across random seeds, so differences of that size are within model noise."]
    (REPORTS / "position_correction_comparison.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
