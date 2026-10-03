"""
Lightweight integrity tests for TransferLab.

They guard the failure points that would silently corrupt results:
schema, duplicate keys, the target formula, the official feature list,
the 2024 lock in validation outputs, the position correction, and paths.

Run from the project root:  python -m pytest -q
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SCRIPTS = ROOT / "scripts"

# Original snapshot-position dataset: archived reference, must stay unchanged.
OFFICIAL = PROCESSED / "market_acceleration_features_2020_2024.csv"
# Official model input since the position correction.
CORRECTED = PROCESSED / "market_acceleration_features_2020_2024_season_position.csv"
LOCKED_PRED = PROCESSED / "locked_rf_predictions_2021_2023.csv"
INTERVALS = PROCESSED / "predictions_with_intervals.csv"
OFFICIAL_SCRIPT = SCRIPTS / "generate_locked_rf_predictions.py"

KEY = ["player_name", "season"]
POSITIONS = ["Attack", "Midfield", "Defender", "Goalkeeper"]
GROUP_PREFIX = {"Attack": "attack_", "Midfield": "midfield_",
                "Defender": "defender_", "Goalkeeper": "goalkeeper_"}


def official_features() -> list:
    """Read BASE_FEATURES + MARKET_FEATURES from the official script without running it."""
    tree = ast.parse(OFFICIAL_SCRIPT.read_text(encoding="utf-8"))
    lists = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("BASE_FEATURES", "MARKET_FEATURES"):
                    lists[target.id] = [ast.literal_eval(e) for e in node.value.elts]
    return lists["BASE_FEATURES"] + lists["MARKET_FEATURES"]


@pytest.fixture(scope="module")
def official():
    return pd.read_csv(OFFICIAL)


@pytest.fixture(scope="module")
def corrected():
    if not CORRECTED.exists():
        pytest.skip("corrected dataset not generated yet (scripts/apply_season_positions.py)")
    return pd.read_csv(CORRECTED)


# ---------------------------------------------------------------- datasets
@pytest.mark.parametrize("which", ["official", "corrected"])
def test_required_columns_and_features(which, request):
    df = request.getfixturevalue(which)
    required = KEY + ["position", "current_market_value_eur", "next_market_value_eur", "log_value_change"]
    feats = official_features()
    missing = [c for c in required + feats if c not in df.columns]
    assert not missing, f"missing columns: {missing}"


def test_feature_list_is_consistent():
    feats = official_features()
    assert len(feats) == 60, len(feats)
    assert len(set(feats)) == 60, "duplicate feature names"
    assert "log_value_change" not in feats and "next_market_value_eur" not in feats, "target leaked into features"


@pytest.mark.parametrize("which", ["official", "corrected"])
def test_no_duplicate_player_seasons(which, request):
    df = request.getfixturevalue(which)
    assert not df.duplicated(KEY).any()


@pytest.mark.parametrize("which", ["official", "corrected"])
def test_target_formula(which, request):
    df = request.getfixturevalue(which)
    assert (df["current_market_value_eur"] > 0).all() and (df["next_market_value_eur"] > 0).all()
    expected = np.log(df["next_market_value_eur"] / df["current_market_value_eur"])
    assert np.allclose(df["log_value_change"], expected, atol=1e-9)


def test_season_coverage(official):
    assert sorted(official["season"].unique()) == [2020, 2021, 2022, 2023, 2024]


# ---------------------------------------------------------------- position correction
def test_corrected_positions_are_consistent(corrected):
    assert set(corrected["position"]) <= set(POSITIONS)
    onehot = corrected[[f"pos_{p}" for p in POSITIONS]]
    assert (onehot.sum(axis=1) == 1).all(), "each row needs exactly one position flag"
    for p in POSITIONS:
        assert (corrected.loc[corrected[f"pos_{p}"] == 1, "position"] == p).all()


def test_position_specific_features_only_for_own_position(corrected):
    for p, prefix in GROUP_PREFIX.items():
        cols = [c for c in corrected.columns if c.startswith(prefix)]
        assert cols, prefix
        others = corrected["position"] != p
        assert corrected.loc[others, cols].isna().all().all(), f"{prefix}* filled for non-{p} rows"


def test_correction_leaves_other_columns_untouched(official, corrected):
    rebuilt = {"position", "position_snapshot", "position_source",
               "mv_pct_within_position_season", "minutes_pct_within_position_season"}
    prefixes = tuple(GROUP_PREFIX.values()) + ("pos_",)
    untouched = [c for c in official.columns if c not in rebuilt and not c.startswith(prefixes)]
    assert len(official) == len(corrected)
    pd.testing.assert_frame_equal(official[untouched].reset_index(drop=True),
                                  corrected[untouched].reset_index(drop=True))
    assert (corrected["position_snapshot"].values == official["position"].values).all()


def test_goalkeepers_unchanged(official, corrected):
    assert ((official["position"] == "Goalkeeper") == (corrected["position"] == "Goalkeeper")).all()


# ---------------------------------------------------------------- outputs
def test_validation_predictions_never_contain_2024():
    pred = pd.read_csv(LOCKED_PRED)
    assert set(pred["season"].unique()) == {2021, 2022, 2023}
    expected = {"season", "player", "current_market_value_eur", "actual_next_market_value_eur",
                "predicted_log_change", "predicted_next_market_value_eur", "absolute_error_eur"}
    assert expected <= set(pred.columns)
    assert np.allclose(pred["predicted_next_market_value_eur"],
                       pred["current_market_value_eur"] * np.exp(pred["predicted_log_change"]))


def test_validation_predictions_have_player_names():
    pred = pd.read_csv(LOCKED_PRED)
    assert pred["player"].notna().all() and (pred["player"] != "Unknown").all()


def test_official_script_uses_corrected_dataset():
    text = OFFICIAL_SCRIPT.read_text(encoding="utf-8")
    assert '"market_acceleration_features_2020_2024_season_position.csv"' in text
    assert '"market_acceleration_features_2020_2024.csv"' not in text


def test_official_predictions_use_corrected_positions(corrected):
    pred = pd.read_csv(LOCKED_PRED).rename(columns={"player": "player_name"})
    merged = pred.merge(corrected[KEY + ["position", "position_snapshot"]], on=KEY,
                        how="left", suffixes=("_pred", ""), validate="one_to_one")
    assert merged["position"].notna().all(), "prediction rows not found in corrected dataset"
    assert (merged["position_pred"] == merged["position"]).all()
    # the corrected positions differ from the snapshot for some validation rows
    assert (merged["position"] != merged["position_snapshot"]).sum() > 0


def test_interval_file_has_expected_columns():
    pred = pd.read_csv(INTERVALS)
    assert set(pred["season"].unique()) <= {2021, 2022, 2023}
    assert "predicted_next_market_value_eur" in pred.columns
    assert any("lower" in c for c in pred.columns) and any("upper" in c for c in pred.columns)


# ---------------------------------------------------------------- portability
def test_no_hardcoded_machine_paths():
    pattern = re.compile(r'[A-Za-z]:\\\\?Users|SAI SUDHISH|r"\.\.\\')
    offenders = [p.name for p in SCRIPTS.glob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert not offenders, offenders
