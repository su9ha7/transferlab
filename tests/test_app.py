"""Dashboard tests: the app data matches the locked results, pages run, and wording stays honest."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "data" / "app"


def test_app_data_matches_final_results():
    fc = pd.read_csv(APP / "forecasts.csv")
    m = json.loads((APP / "metrics.json").read_text(encoding="utf-8"))
    final = pd.read_csv(ROOT / "data" / "processed" / "final_2024_evaluation_metrics.csv", index_col=0)["value"]
    assert fc.groupby("season").size().to_dict() == {2021: 321, 2022: 335, 2023: 341, 2024: 335}
    assert not fc.duplicated(["player_name", "season"]).any()
    t = fc[fc.season == 2024]
    assert abs(t.abs_error.mean() - float(final["mae_eur"])) < 1
    assert abs(m["seasons"]["2024"]["mae"] - float(final["mae_eur"])) < 1
    assert abs(t.in_range80.mean() * 100 - float(final["coverage_relative_80_pct"])) < 1e-6
    assert (fc.range80_low <= fc.predicted_next_market_value_eur).all()
    assert (fc.predicted_next_market_value_eur <= fc.range80_high).all()
    assert (fc.range90_low <= fc.range80_low + 1e-6).all() and (fc.range80_high <= fc.range90_high + 1e-6).all()


def test_app_uses_season_positions():
    fc = pd.read_csv(APP / "forecasts.csv")
    ds = pd.read_csv(ROOT / "data" / "processed" / "market_acceleration_features_2020_2024_season_position.csv")
    merged = fc.merge(ds[["player_name", "season", "position"]], on=["player_name", "season"], suffixes=("", "_ds"))
    assert (merged.position == merged.position_ds).all()


def test_ranges_never_called_confidence_intervals():
    files = [ROOT / "app.py", *sorted((ROOT / "transferlab_app").rglob("*.py"))]
    for f in files:
        text = f.read_text(encoding="utf-8").lower()
        for m in re.finditer(r"confidence interval", text):
            assert "not" in text[max(0, m.start() - 25):m.start()], f"{f.name}: '{text[m.start()-40:m.end()]}'"


@pytest.mark.parametrize("page", ["forecast", "performance", "errors", "method"])
def test_pages_render_without_errors(page, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    script = tmp_path / f"page_{page}.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from transferlab_app.core import apply_theme\n"
        f"from transferlab_app.views import {page} as p\n"
        "apply_theme(); p.render()\n", encoding="utf-8")
    at = AppTest.from_file(str(script), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
