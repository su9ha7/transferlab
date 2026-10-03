"""
Controlled data correction: replace the snapshot `position` with the
season-specific position (approved `wide_neutral` mapping) and rebuild ONLY
the columns that depend on position.

Position-dependent columns (and the script that originally built them):
    pos_Attack, pos_Midfield, pos_Defender, pos_Goalkeeper   build_claude_features.py
    attack_* / midfield_* / defender_* / goalkeeper_*        build_claude_features.py
        (same underlying per-90 stats, kept only for the player's position)
    mv_pct_within_position_season                            add_context_features.py
    minutes_pct_within_position_season                       add_context_features.py

Everything else (target, market value, age, minutes, xG/xA, market-history
features, ...) does not depend on position and is copied unchanged.
Source-row matching in merge_position_features.py is unaffected: no player
appears under more than one position folder in the PL stats source for any
season, so each row keeps the same underlying per-90 stats.

Safety check: the rebuild is first run with the SNAPSHOT positions and must
reproduce the official dataset exactly; only then is the corrected file written.

Inputs (read-only):
    data/processed/market_acceleration_features_2020_2024.csv     official dataset
    data/processed/ml_ready_dataset_per90_enriched.csv            per-90 source columns
    reports/position_audit_player_seasons_wide_neutral.csv        approved mapping
Outputs (new files; the official dataset is not modified):
    data/processed/market_acceleration_features_2020_2024_season_position.csv
    reports/position_correction_cell_changes.csv
    reports/position_correction_summary.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OFFICIAL = PROCESSED / "market_acceleration_features_2020_2024.csv"
PER90 = PROCESSED / "ml_ready_dataset_per90_enriched.csv"
MAPPING = ROOT / "reports" / "position_audit_player_seasons_wide_neutral.csv"
OUT_DATA = PROCESSED / "market_acceleration_features_2020_2024_season_position.csv"
OUT_CELLS = ROOT / "reports" / "position_correction_cell_changes.csv"
OUT_SUMMARY = ROOT / "reports" / "position_correction_summary.txt"

KEY = ["player_name", "season"]
POSITIONS = ["Attack", "Midfield", "Defender", "Goalkeeper"]

# Copied verbatim from scripts/build_claude_features.py
POSITION_FEATURES = {
    "attack": {
        "attack_shots_per_90": "pl_totalShots_per90",
        "attack_shots_on_target_per_90": "pl_shotsOnTargetIncGoals_per90",
        "attack_touches_box_per_90": "pl_totalTouchesInOppositionBox_per90",
        "attack_successful_dribbles_per_90": "pl_successfulDribbles_per90",
        "attack_unsuccessful_dribbles_per_90": "pl_unsuccessfulDribbles_per90",
    },
    "midfield": {
        "midfield_key_passes_per_90": "pl_keyPassesAttemptAssists_per90",
        "midfield_through_balls_per_90": "pl_throughBalls_per90",
        "midfield_passes_per_90": "pl_successfulShortPasses_per90",
        "midfield_recoveries_per_90": "pl_recoveries_per90",
        "midfield_tackles_won_per_90": "pl_tacklesWon_per90",
        "midfield_ground_duels_won_per_90": "pl_groundDuelsWon_per90",
        "midfield_ground_duels_per_90": "pl_groundDuels_per90",
    },
    "defender": {
        "defender_tackles_won_per_90": "pl_tacklesWon_per90",
        "defender_interceptions_per_90": "pl_interceptions_per90",
        "defender_clearances_per_90": "pl_totalClearances_per90",
        "defender_aerial_duels_won_per_90": "pl_aerialDuelsWon_per90",
        "defender_aerial_duels_per_90": "pl_aerialDuels_per90",
        "defender_ground_duels_won_per_90": "pl_groundDuelsWon_per90",
        "defender_ground_duels_per_90": "pl_groundDuels_per90",
        "defender_passes_per_90": "pl_successfulShortPasses_per90",
    },
    "goalkeeper": {
        "goalkeeper_saves_per_90": "saves_per_90",
        "goalkeeper_goals_prevented_per_90": "goals_prevented_per_90",
        "goalkeeper_clean_sheet_pct": "clean_sheet_pct",
        "goalkeeper_high_claims_per_90": "high_claims_per_90",
        "goalkeeper_punches_per_90": "punches_per_90",
        "goalkeeper_long_ball_accuracy": "accurateLongBallsPercentage",
    },
}
PCT_FEATURES = {"mv_pct_within_position_season": "current_market_value_eur",
                "minutes_pct_within_position_season": "minutes_played"}
REBUILT = ([f"pos_{p}" for p in POSITIONS]
           + [c for grp in POSITION_FEATURES.values() for c in grp]
           + list(PCT_FEATURES))


def rebuild(base: pd.DataFrame, source: pd.DataFrame, position: pd.Series) -> pd.DataFrame:
    """Recompute position-dependent columns exactly as the original scripts did."""
    out = base.copy()
    out["position"] = position.values
    pos = out["position"].astype(str).str.lower()

    for p in POSITIONS:                                   # build_claude_features.py
        out[f"pos_{p}"] = (pos == p.lower()).astype(int)
    for group, cols in POSITION_FEATURES.items():
        for new, src in cols.items():
            out[new] = source[src].where(pos == group).values

    for new, col in PCT_FEATURES.items():                 # add_context_features.py
        out[new] = (out.groupby(["season", "position"])[col]
                       .rank(pct=True, method="average")
                       .replace([np.inf, -np.inf], np.nan))
    return out


def differing(a: pd.DataFrame, b: pd.DataFrame, cols) -> pd.DataFrame:
    """Boolean frame: True where a and b differ (NaN == NaN; floats compared with tolerance)."""
    res = {}
    for c in cols:
        x, y = a[c], b[c]
        both_nan = x.isna() & y.isna()
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            same = both_nan | np.isclose(x.astype(float), y.astype(float), rtol=1e-12, atol=1e-12, equal_nan=True)
        else:
            same = both_nan | (x.astype(str) == y.astype(str))
        res[c] = ~same
    return pd.DataFrame(res, index=a.index)


def main() -> None:
    official = pd.read_csv(OFFICIAL, float_precision="round_trip")  # exact floats -> untouched columns re-written byte-identically
    source = pd.read_csv(PER90, low_memory=False)
    mapping = pd.read_csv(MAPPING)

    # Align per-90 source and mapping to the official row order
    for name, frame in [("per90", source), ("mapping", mapping)]:
        assert not frame.duplicated(KEY).any(), f"duplicate keys in {name}"
    src = official[KEY].merge(source, on=KEY, how="left", validate="one_to_one",
                              suffixes=("", "_src"))
    m = official[KEY].merge(mapping[KEY + ["snapshot_position", "season_position", "source"]],
                            on=KEY, how="left", validate="one_to_one")
    assert src["position"].notna().all() and m["season_position"].notna().all(), "unmatched rows"
    assert (m["snapshot_position"].values == official["position"].values).all(), \
        "mapping snapshot does not match official position column"

    # 1) Reproduction check with snapshot positions
    repro = rebuild(official, src, official["position"])
    bad = differing(repro, official, REBUILT)
    if bad.values.any():
        raise SystemExit("Reproduction check FAILED - rebuild does not match official data:\n"
                         + bad.sum()[bad.sum() > 0].to_string())
    print(f"Reproduction check passed: {len(REBUILT)} columns x {len(official)} rows identical.")

    # 2) Corrected rebuild
    corrected = rebuild(official, src, m["season_position"])
    corrected.insert(corrected.columns.get_loc("position") + 1, "position_snapshot", official["position"].values)
    corrected.insert(corrected.columns.get_loc("position_snapshot") + 1, "position_source", m["source"].values)

    untouched = [c for c in official.columns if c not in REBUILT + ["position"]]
    assert not differing(corrected, official, untouched).values.any(), "non-position column changed"
    corrected.to_csv(OUT_DATA, index=False)

    # 3) Impact report
    diff = differing(corrected, official, ["position"] + REBUILT)
    cells = []
    for i in np.where(diff.values.any(axis=1))[0]:
        for c in diff.columns[diff.iloc[i].values]:
            cells.append({"player_name": official.at[i, "player_name"], "season": official.at[i, "season"],
                          "column": c, "old": official.at[i, c], "new": corrected.at[i, c],
                          "position_changed": bool(diff.at[i, "position"])})
    cells = pd.DataFrame(cells)
    cells.to_csv(OUT_CELLS, index=False)

    pos_changed = diff["position"]
    per_col = diff.sum().rename("rows_changed")
    model_feats = [c for c in REBUILT if c != "minutes_pct_within_position_season"]
    lines = [
        "POSITION CORRECTION IMPACT (wide_neutral mapping)",
        "=" * 60,
        f"Rows: {len(official)}",
        f"Rows whose position changed: {int(pos_changed.sum())}",
        f"Rows with any changed model feature: {int(diff[model_feats].any(axis=1).sum())}",
        f"  of which position unchanged (percentile shifted only): "
        f"{int((diff[model_feats].any(axis=1) & ~pos_changed).sum())}",
        "",
        "Rows changed per column:",
        per_col[per_col > 0].to_string(),
        "",
        "Position counts (snapshot -> corrected):",
        pd.DataFrame({"snapshot": official["position"].value_counts(),
                      "corrected": corrected["position"].value_counts()}).to_string(),
        "",
        "Untouched columns verified identical: " + str(len(untouched)),
        f"Output: {OUT_DATA.relative_to(ROOT)}",
    ]
    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
