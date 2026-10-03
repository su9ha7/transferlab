"""
Assemble the dashboard's data from the FINALIZED outputs. No model is trained or run.

Inputs (read-only):
  data/processed/predictions_with_intervals.csv          2021-2023 rolling-validation forecasts + ranges
  data/processed/final_2024_evaluation_predictions.csv   locked 2024 test forecasts + ranges
  data/processed/final_2024_evaluation_metrics.csv       locked 2024 metrics
  data/processed/market_acceleration_features_2020_2024_season_position.csv   player context
  data/processed/player_info.csv                         Transfermarkt player ids
  data/raw/transfermarket/transfermarkt-datasets.duckdb  (optional) valuation history

Outputs (committed; the app reads only these):
  data/app/forecasts.csv
  data/app/valuation_history.csv   (only rebuilt when the DuckDB file is present)
  data/app/metrics.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "data" / "app"
DB = ROOT / "data" / "raw" / "transfermarket" / "transfermarkt-datasets.duckdb"

STATS = {
    "Attack": ["expected_goals_per_90", "expected_assists_per_90", "attack_shots_per_90",
               "attack_shots_on_target_per_90", "attack_touches_box_per_90",
               "attack_successful_dribbles_per_90"],
    "Midfield": ["expected_goals_per_90", "expected_assists_per_90", "midfield_key_passes_per_90",
                 "midfield_through_balls_per_90", "midfield_passes_per_90", "midfield_recoveries_per_90",
                 "midfield_tackles_won_per_90", "midfield_ground_duels_won_per_90"],
    "Defender": ["defender_tackles_won_per_90", "defender_interceptions_per_90", "defender_clearances_per_90",
                 "defender_aerial_duels_won_per_90", "defender_ground_duels_won_per_90", "defender_passes_per_90",
                 "expected_assists_per_90"],
    "Goalkeeper": ["goalkeeper_saves_per_90", "goalkeeper_goals_prevented_per_90", "goalkeeper_clean_sheet_pct",
                   "goalkeeper_high_claims_per_90", "goalkeeper_long_ball_accuracy"],
}
MARKET = ["tm_mv_change_3m_pct", "tm_mv_change_6m_pct", "tm_mv_change_12m_pct", "tm_up_revisions_12m",
          "tm_down_revisions_12m", "tm_days_since_update", "mv_change_1y_pct"]
ALL_STATS = sorted({c for cols in STATS.values() for c in cols})


def main():
    val = pd.read_csv(P / "predictions_with_intervals.csv").rename(columns={"player": "player_name"})
    val = val.assign(
        split="Rolling validation", range_calibration="in-sample (same 2021-23 rows)",
        range80_low=val["relative_80_lower"], range80_high=val["relative_80_upper"],
        range90_low=val["relative_90_lower"], range90_high=val["relative_90_upper"])
    test = pd.read_csv(P / "final_2024_evaluation_predictions.csv").rename(columns={"player": "player_name"})
    test = test.assign(
        split="Final test", range_calibration="out-of-sample (calibrated on 2021-23)",
        range80_low=test["relative_80_lower"], range80_high=test["relative_80_upper"],
        range90_low=test["relative_90_lower"], range90_high=test["relative_90_upper"])
    keep = ["season", "player_name", "split", "range_calibration", "current_market_value_eur",
            "actual_next_market_value_eur", "predicted_next_market_value_eur", "predicted_log_change",
            "range80_low", "range80_high", "range90_low", "range90_high"]
    fc = pd.concat([val[keep], test[keep]], ignore_index=True)

    ds = pd.read_csv(P / "market_acceleration_features_2020_2024_season_position.csv")
    # within season x position percentile for display (higher = more of the stat)
    for c in ALL_STATS:
        ds[c + "__pct"] = ds.groupby(["season", "position"])[c].rank(pct=True)
    ctx = ["player_name", "season", "age", "position", "minutes_played", "appearances", "assists_per_90"] \
        + ALL_STATS + [c + "__pct" for c in ALL_STATS] + MARKET
    fc = fc.merge(ds[ctx], on=["player_name", "season"], how="left", validate="one_to_one")
    ids = pd.read_csv(P / "player_info.csv", usecols=["player_name", "player_id"])
    fc = fc.merge(ids, on="player_name", how="left", validate="many_to_one")

    fc["abs_error"] = (fc["actual_next_market_value_eur"] - fc["predicted_next_market_value_eur"]).abs()
    fc["naive_abs_error"] = (fc["actual_next_market_value_eur"] - fc["current_market_value_eur"]).abs()
    fc["in_range80"] = fc["actual_next_market_value_eur"].between(fc["range80_low"], fc["range80_high"])
    fc["in_range90"] = fc["actual_next_market_value_eur"].between(fc["range90_low"], fc["range90_high"])
    assert fc["position"].notna().all() and len(fc) == 997 + 335
    OUT.mkdir(parents=True, exist_ok=True)
    fc.to_csv(OUT / "forecasts.csv", index=False)

    # ---- metrics
    def block(g):
        mae, naive = g["abs_error"].mean(), g["naive_abs_error"].mean()
        err = g["actual_next_market_value_eur"] - g["predicted_next_market_value_eur"]
        nerr = g["actual_next_market_value_eur"] - g["current_market_value_eur"]
        return {"rows": int(len(g)), "mae": mae, "naive_mae": naive, "improvement_pct": (1 - mae / naive) * 100,
                "rmse": float(np.sqrt((err ** 2).mean())), "naive_rmse": float(np.sqrt((nerr ** 2).mean())),
                "median_ae": g["abs_error"].median(),
                "beats_naive_pct": float((g["abs_error"] < g["naive_abs_error"]).mean() * 100),
                "coverage80_pct": float(g["in_range80"].mean() * 100),
                "coverage90_pct": float(g["in_range90"].mean() * 100)}
    seasons = {int(s): block(g) for s, g in fc.groupby("season")}
    vrows = fc[fc.split == "Rolling validation"]
    final = pd.read_csv(P / "final_2024_evaluation_metrics.csv", index_col=0)["value"]
    metrics = {
        "seasons": seasons,
        "validation_pooled": block(vrows),
        "validation_mean_of_folds_mae": float(np.mean([seasons[s]["mae"] for s in (2021, 2022, 2023)])),
        "final_test": {k: (float(v) if k.endswith(("_eur", "_pct")) else v) for k, v in final.items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    # ---- valuation history (optional; needs raw DuckDB)
    if DB.exists():
        import duckdb
        con = duckdb.connect(str(DB), read_only=True)
        con.register("ids", fc[["player_id"]].dropna().drop_duplicates().astype({"player_id": int}))
        hist = con.sql("""SELECT v.player_id, CAST(v.date AS DATE) AS date, v.market_value_in_eur AS value_eur
                          FROM player_valuations v JOIN ids USING (player_id)
                          WHERE v.date BETWEEN DATE '2018-07-01' AND DATE '2026-07-31'
                          ORDER BY v.player_id, v.date""").df()
        con.close()
        hist.to_csv(OUT / "valuation_history.csv", index=False)
        print("valuation history rows:", len(hist))
    else:
        print("DuckDB not found - keeping existing data/app/valuation_history.csv")
    print("forecasts:", fc.shape, " metrics written")


if __name__ == "__main__":
    main()
