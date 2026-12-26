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


def test_live_prices_are_complete_and_sane():
    d = pd.read_csv(APP / "live_players.csv")
    p = pd.read_csv(APP / "live_percentiles.csv")
    m = json.loads((APP / "live_metrics.json").read_text(encoding="utf-8"))
    assert len(d) == m["players"] and d.team.nunique() == 20 and d.groupby("team").size().min() >= 15
    assert not d.player_id.duplicated().any() and d[["name", "role", "price_now", "price_end"]].notna().all().all()
    assert (d.price_low <= d.price_now).all() and (d.price_now <= d.price_high).all()
    assert p.percentile.between(0, 100).all() and set(p.player_id) <= set(d.player_id)
    # Catch broken data only. A bad week for the model must still be published, so it is not a test failure.
    assert m["test_price"]["mae"] < 3 * m["test_old_value"]["mae"]
    v = d[d.tm_value.notna()]
    assert 0.85 < v.price_now.sum() / v.tm_value.sum() < 1.15


def test_missed_games_are_explained():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import update_live as u
    gw = pd.DataFrame([(p, f"2026-11-{d:02d}T15:00:00Z", m) for p, mins in [(1, [90, 0, 0]), (2, [90, 0, 0]), (3, [0, 0, 90])]
                       for d, m in zip((1, 8, 15), mins)], columns=["element", "kickoff_time", "minutes"])
    log = pd.DataFrame({"taken_at": [f"2026-{d}T08:00:00Z" for d in ("10-31", "11-07", "11-14")],
                        "unavailable": ["3:s", "1:i", "1:i"]})
    m = u.missed_games(gw, log, "2026-11-30T00:00:00Z")
    assert m.loc[1, ["games_played", "games_out", "games_unused"]].tolist() == [1, 2, 0]      # injured
    assert m.loc[2, ["games_played", "games_out", "games_unused"]].tolist() == [1, 0, 2]      # benched
    assert m.loc[3, ["games_played", "games_out", "games_unused"]].tolist() == [1, 1, 1]      # suspended, then benched
    assert m["out_now"].to_dict() == {1: 1, 2: 0, 3: 0}


def test_track_record_compares_saved_gaps_with_the_next_update():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import update_live as u
    row = {"name": "x", "team": "y", "minutes": 900, "price_now": 12e6, "tm_value": 10e6}
    h = pd.DataFrame([{**row, "saved_on": day, "update_date": "2026-10-14", "player_id": p, "price_stats": s}
                      for day, flip in (("2026-12-16", 1), ("2026-12-23", -1))
                      for p, s in ((1, 10e6 + flip * 5e6), (2, 10e6 - flip * 5e6), (3, 10e6))])
    new = pd.Series({1: 14e6, 2: 8e6, 3: 10e6})
    assert u.track_record(h, new, "2026-10-14") == []                       # no new update yet
    r = u.track_record(h, new, "2026-12-30")[0]
    assert r["saved_on"] == "2026-12-16"                                    # the earliest list is the one judged
    assert r["groups"]["stats_above"] == {"players": 1, "rose_pct": 100.0, "fell_pct": 0.0, "average_change_pct": 40.0}
    assert r["groups"]["stats_below"]["fell_pct"] == 100 and r["groups"]["in_line"]["average_change_pct"] == 0


def test_shirt_numbers_are_matched_and_unique():
    s = pd.read_csv(ROOT / "data" / "live" / "shirt_numbers.csv")
    d = pd.read_csv(APP / "live_players.csv")
    m = s.dropna(subset=["player_id"])
    assert not m.player_id.duplicated().any() and set(m.player_id) <= set(d.player_id)
    assert s.number.between(1, 99).all()
    named = d.merge(m, on="player_id")
    assert (named.team_x == named.team_y).all()                 # a number is only used for his own club
    assert len(m) / len(d) > 0.85


def test_europe_copy_is_used_when_the_source_is_gone():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import update_live
    assert update_live.europe_source(str(ROOT / "no-such-folder")) == str(update_live.EU_COPY)
    for name in ("profiles.js", "positions.js", "cups.js", "players-2024-25.js", "players-2025-26.js",
                 "players-2026-27.js", "LICENSE"):
        assert (update_live.EU_COPY / name).stat().st_size > 1000


def test_style_drift_is_consistent():
    import numpy as np
    prof = pd.read_csv(APP / "style_profiles.csv")
    drift = pd.read_csv(APP / "style_drift.csv")
    m = json.loads((APP / "style_metrics.json").read_text(encoding="utf-8"))
    names = set(pd.read_csv(ROOT / "data" / "live" / "style_archetypes.csv")["name"])
    keys = [d["key"] for d in m["dims"]]
    assert len(keys) == 15 and len(names) == 8
    assert not prof.duplicated(["pid", "season"]).any() and set(prof.season) <= set(m["seasons"])
    assert set(prof.pid) <= set(pd.read_csv(APP / "live_players.csv").player_id)
    pct = prof[[f"pct_{k}" for k in keys]]
    assert ((pct >= 0) & (pct <= 100) | pct.isna()).all().all() and set(prof.archetype) <= names
    assert (prof.minutes >= 450).all()
    # a number is only flagged when it moved beyond its chance band, and the season test counts those flags
    d = drift[[f"d_{k}" for k in keys]].to_numpy()
    band = drift[[f"band_{k}" for k in keys]].to_numpy()
    real = drift[[f"real_{k}" for k in keys]].to_numpy()
    assert (np.abs(d)[real] >= band[real] - 0.01).all() and (np.abs(d)[~real] <= band[~real] + 0.01).all()   # rounded
    assert (drift.real_dims == real.sum(1)).all()
    assert (drift["from"] < drift.to).all()
    # catch broken data: a fingerprint must recognise the same player next season far better than chance, and two
    # sources describing the same matches must agree far better than two different players do
    assert m["self_match"]["top1_pct"] > 10 * m["self_match"]["chance_top1_pct"]
    assert m["source_check"]["same_player_gap"] * 3 < m["source_check"]["different_player_gap"]
    assert 1 <= m["noise_check"]["inflation_used"] < 4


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


@pytest.mark.parametrize("page", ["price_tags", "live", "style", "how", "forecast", "performance", "errors", "method"])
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
