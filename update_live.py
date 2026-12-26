"""
Price every player in the current Premier League squads and rank him against Europe.

Run:  python scripts/update_live.py
      (.github/workflows/update-live.yml runs it every week and commits the result)

Sources, downloaded on each run
  pl-catalogue          github.com/oladeeayo/pl-catalogue          squads, match stats, Transfermarkt values
                        (non-commercial use, attribution required)
  football-player-stats github.com/vttoly/football-player-stats    this season's top-5-league stats and roles (MIT).
                        Taken down in December 2026: when it cannot be reached, the copy in data/europe/ is used
                        (this season's Europe numbers then run to mid-December).

Already in this repo
  data/processed/*, data/app/valuation_history.csv      past seasons
  data/live/europe_2025_26_reference.csv                per-90 stats across the top five leagues in 2025/26

  data/live/availability.csv                            who was injured, suspended or doubtful, one line per update.
                                                        Each run adds today's line, so missed games can be explained.

  data/live/gap_history.csv                             every week's stats price, predicted price and market value.
                                                        Saved weeks are never changed: this is the track record.

Outputs for the dashboard
  data/app/live_players.csv, data/app/live_percentiles.csv, data/app/live_metrics.json

Three separate estimates are made:
  price_now    "What would Transfermarkt say?" His value BEFORE the last big Transfermarkt update + this season so
               far. Each player is priced by models that never saw his own updated value, so the gap to
               Transfermarkt is a real prediction error.
  price_stats  The same question using no price, fee or club name: age, position, contract, results, and his output
               this season, in the last two seasons (league and Europe) and over his Premier League career.
  price_end    Forecast for the end of the season, starting from his current value.
"""
import argparse
import io
import json
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
P, APP, LIVE = ROOT / "data" / "processed", ROOT / "data" / "app", ROOT / "data" / "live"
PL_URL = "https://raw.githubusercontent.com/oladeeayo/pl-catalogue/main/data/2026-27"
EU_URL = "https://raw.githubusercontent.com/vttoly/football-player-stats/main/data"
EU_COPY = ROOT / "data" / "europe"        # last good copy (16 Dec 2026), used when EU_URL cannot be reached
EU_COPY_DATE = "16 Dec"
SEASON = 2026
GAP = 0.25                 # stats price this far from the market value counts as a gap
MIN_MINUTES = 450          # below this, per-90 numbers are mostly noise
AGE_EDGES = [0, 21, 24, 27, 30, 99]

POSITION = {"GKP": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}
ROLE = {"GK": "Goalkeeper", "CB": "Centre-back", "LB": "Full-back", "RB": "Full-back", "DM": "Central midfielder",
        "CM": "Central midfielder", "AM": "Winger or attacking midfielder", "LM": "Winger or attacking midfielder",
        "RM": "Winger or attacking midfielder", "LW": "Winger or attacking midfielder",
        "RW": "Winger or attacking midfielder", "SS": "Striker", "CF": "Striker"}
TM_ROLE = {"Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "LB", "Right-Back": "RB",
           "Defensive Midfield": "DM", "Central Midfield": "CM", "Attacking Midfield": "AM", "Left Midfield": "LM",
           "Right Midfield": "RM", "Left Winger": "LW", "Right Winger": "RW", "Second Striker": "SS",
           "Centre-Forward": "CF"}
FALLBACK_ROLE = {"GKP": "Goalkeeper", "DEF": "Centre-back", "MID": "Central midfielder", "FWD": "Striker"}

# metric: (label, pl-catalogue column, comparison group, higher is better)
#   "live" = top-5-league players this season; "ref" = top-5-league players over the whole of 2025/26
METRICS = {
    "goals": ("Goals", "opta_goals", "live", True),
    "assists": ("Assists", "opta_assists", "live", True),
    "shots_on_target": ("Shots on target", "opta_shots_on_target", "live", True),
    "xg": ("Expected goals", "opta_xg", "ref", True),
    "xa": ("Expected assists", "opta_xa", "ref", True),
    "chances": ("Chances created", "opta_chances_created", "ref", True),
    "passes": ("Passes completed", "opta_successful_passes", "ref", True),
    "final_third": ("Final-third passes completed", "opta_successful_final_third_passes", "ref", True),
    "tackles": ("Tackles", "opta_tackles", "ref", True),
    "interceptions": ("Interceptions", "opta_interceptions", "ref", True),
    "recoveries": ("Ball recoveries", "opta_recoveries", "ref", True),
    "clearances": ("Clearances", "opta_clearances", "ref", True),
    "blocks": ("Blocks", "opta_blocks", "ref", True),
    "aerials": ("Aerial duels won", "opta_aerial_duels_won", "ref", True),
    "ground_duels": ("Ground duels won", "opta_ground_duels_won", "ref", True),
    "saves_pct": ("Save rate (%)", "opta_save_perc", "live", True),
    "conceded": ("Goals conceded", "opta_goals_conceded", "live", False),
    "clean_sheets": ("Clean-sheet rate (%)", None, "live", True),
    "goals_prevented": ("Goals prevented", "opta_goals_prevented", "ref", True),
}
RATES = {"saves_pct", "clean_sheets"}      # already a rate, not per 90
ROLE_METRICS = {
    "Striker": ["goals", "xg", "shots_on_target", "assists", "xa", "chances", "aerials"],
    "Winger or attacking midfielder": ["goals", "xg", "shots_on_target", "assists", "xa", "chances", "final_third",
                                       "ground_duels"],
    "Central midfielder": ["passes", "final_third", "chances", "xa", "tackles", "interceptions", "recoveries",
                           "ground_duels"],
    "Full-back": ["xa", "chances", "final_third", "passes", "tackles", "interceptions", "ground_duels", "aerials"],
    "Centre-back": ["aerials", "clearances", "blocks", "interceptions", "tackles", "recoveries", "passes",
                    "final_third"],
    "Goalkeeper": ["saves_pct", "goals_prevented", "conceded", "clean_sheets"],
}
GW_STATS = ["goals_scored", "assists", "clean_sheets", "saves", "bonus", "influence", "creativity", "threat",
            "clearances_blocks_interceptions", "recoveries", "tackles", "expected_goals", "expected_assists",
            "expected_goals_conceded"]
# min_share and start_share count only the games a player was available for.
STATS = (["age", "min_share", "start_share", "out_share", "unused_share", "out_now", "team_ppg", "contract", "ls_minutes", "ls_goals", "ls_assists"]
         + [f"{c}_90" for c in GW_STATS] + [f"p_{x}" for x in POSITION])
FULL = STATS + ["log_prior", "change_1y", "from_peak", "log_fee", "fee_vs_prior", "team_value"]
PAST = ([f"h{y}_{c}" for y in (1, 2) for c in ("min", "starts", "gls", "ast", "sh", "sot", "gls_90", "ast_90", "sh_90",
                                                "sot_90", "team_gd", "cl_min", "cl_gls", "cl_ast", "el_min")]
        + ["career_minutes", "career_goals", "career_assists", "career_seasons", "career_best_goals",
           "prior_total_points", "years_from_25", "young_minutes"] + [f"r_{x}" for x in sorted(set(ROLE.values()))])
STATS_PAST = STATS + PAST          # price_stats: knows a star has done it for years, not just this autumn
NO_PRIOR = STATS_PAST + ["log_fee", "team_value", "fpl_price"]
END = ["log_value", "since_summer", "from_peak", "age", "pos_Attack", "pos_Midfield", "pos_Defender", "pos_Goalkeeper"]


# ------------------------------------------------------------------ loading
def europe_source(eu: str) -> str:
    """The Europe data folder to use: the one asked for, or the copy in data/europe/ if it cannot be reached."""
    try:
        read(eu, "profiles.js")
        return eu
    except (OSError, ValueError) as e:                  # HTTP 404, no network, missing folder
        print(f"Europe data not reachable at {eu} ({e}); using the copy in {EU_COPY}")
        return str(EU_COPY)


def read(base: str, name: str) -> str:
    if base.startswith("http"):
        with urllib.request.urlopen(f"{base}/{name}", timeout=60) as r:
            return r.read().decode("utf-8")
    return (Path(base) / name).read_text(encoding="utf-8")


def table(base, name):
    return pd.read_csv(io.StringIO(read(base, name)), low_memory=False)


def js_object(text, marker):
    return json.loads(text[text.index(marker) + len(marker):].rstrip().rstrip(";"))


def norm(name) -> str:
    s = str(name).lower()
    for a, b in {"ø": "o", "ł": "l", "đ": "d", "ß": "ss", "æ": "ae", "ı": "i", "ð": "d", "þ": "th"}.items():
        s = s.replace(a, b)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def name_key(key):
    name, born = key.rsplit("|", 1)
    return norm(name), int(born)


def load_players(pl, eu) -> pd.DataFrame:
    """Everyone currently at a Premier League club, with his values before and after the last big update."""
    d = table(pl, "players.csv")
    d = d[d["status"] != "u"].reset_index(drop=True).copy()      # 'u' = has left the club
    d["tm"] = d["tm_id"].fillna(d["key_transfermarkt"])
    d["born"] = pd.to_datetime(d["date_of_birth"]).dt.year

    # Transfermarkt profiles, matched on full name AND year of birth. Values from Jan-Jul before the season only.
    start = (SEASON - 2000) * 100
    profiles = {}
    for key, v in js_object(read(eu, "profiles.js"), "PROFILE_DATA = ")["players"].items():
        seen = [(v[i + 1], v[i]) for i in range(4, len(v) - 1, 2) if v[i] is not None and v[i + 1]]
        seen = [x for x in seen if start < x[0] <= start + 7]
        profiles[name_key(key)] = (max(seen)[1] * 1000 if seen else np.nan,
                                   v[3] * 1000 if len(v) > 3 and v[3] else np.nan)

    def lookup(r, book, default):
        for n in (r.tm_name, f"{r.first_name} {r.second_name}", r.full_name, r.known_name, r.web_name):
            if pd.notna(n) and pd.notna(r.born) and (norm(n), int(r.born)) in book:
                return book[(norm(n), int(r.born))]
        return default

    found = [lookup(r, profiles, (np.nan, np.nan)) for r in d.itertuples()]
    val = pd.read_csv(P / "player_season_valuations.csv")
    by = {s: g.set_index("player_id")["last_market_value_eur"] for s, g in val.groupby("season")}
    d["summer"] = d["tm"].map(by[SEASON - 1]).fillna(pd.Series([f[0] for f in found], index=d.index))
    d["prior_1y"] = d["tm"].map(by[SEASON - 2])
    d["peak"] = pd.Series([f[1] for f in found], index=d.index)
    last = pd.read_csv(P / "master_player_season_dataset.csv")
    last = last[last["season"] == SEASON - 1].set_index("player_id")
    for new, old in [("ls_minutes", "total_minutes"), ("ls_goals", "goals"), ("ls_assists", "assists")]:
        d[new] = d["tm"].map(last[old])
    t = table(pl, "transfers.csv")
    t = t[(t["saison_id"] == SEASON) & (t["direction"] == "in")].sort_values("fee_eur")
    d["fee"] = d["tm"].map(t.groupby("tm_id")["fee_eur"].last())

    roles = {name_key(k): v for k, v in js_object(read(eu, "positions.js"), "POSITION_DATA = ")["players"].items()}
    role = d["position_tm"].map(TM_ROLE).fillna(pd.Series([lookup(r, roles, None) for r in d.itertuples()], index=d.index))
    d["role"] = role.map(ROLE).fillna(d["position"].map(FALLBACK_ROLE))
    d["name"] = d["tm_name"].fillna(d["known_name"]).fillna(d["first_name"].str.cat(d["second_name"], sep=" "))
    d["name"] = d["name"].fillna(d["web_name"])

    d = past_seasons(d, eu, lookup)
    snaps = table(pl, "market.csv").pivot_table(index="player_id", columns="fetch_date", values="market_value_eur")
    snaps = snaps.where(snaps > 0)              # a value of 0 means "not valued"
    update, before = last_big_update(snaps)
    d["tm_updated"] = d["player_id"].map(snaps[update])             # what the model learns to predict
    d["prior"] = (d["player_id"].map(snaps[before]) if before else d["summer"] * np.nan).fillna(d["summer"])
    d["summer"] = d["summer"].fillna(d["prior"])
    d["tm_value"] = d["player_id"].map(snaps.ffill(axis=1).iloc[:, -1])          # latest, for display
    d.attrs.update(update=update, value_date=snaps.columns[-1])
    return d, roles


def past_seasons(d, eu, lookup):
    """Output over the last two seasons in any top-five league and in Europe, plus the Premier League career."""
    cups = js_object(read(eu, "cups.js"), "CUP_DATA = ")["seasons"]
    people = list(d.itertuples())
    new = {}
    for y in (1, 2):
        first = SEASON - y
        e = season_table(eu, first).drop_duplicates(["player", "born"])
        book = {(norm(a), int(b)): i for i, a, b in zip(e.index, e["player"], e["born"]) if pd.notna(b)}
        rows = e.reindex([lookup(p, book, -1) for p in people])
        nineties = rows["min"].to_numpy(float) / 90
        for c in ("min", "starts", "gls", "ast", "sh", "sot"):
            new[f"h{y}_{c}"] = rows[c].to_numpy(float)
            if c not in ("min", "starts"):
                new[f"h{y}_{c}_90"] = rows[c].to_numpy(float) / (nineties + 5)
        new[f"h{y}_team_gd"] = (rows["ong"].to_numpy(float) - rows["onga"].to_numpy(float)) / (nineties + 5)
        season = cups[f"{first}/{str(first + 1)[-2:]}"]
        for cup, stats in (("cl", (("min", 2), ("gls", 3), ("ast", 4))), ("el", (("min", 2),))):
            book = {name_key(k): v for k, v in season[cup]["rows"].items()} if cup in season else {}
            for c, i in stats:
                new[f"h{y}_{cup}_{c}"] = [float(lookup(p, book, [0] * 5)[i]) for p in people]
    g = pd.read_csv(P / "master_player_season_dataset.csv").groupby("player_id")
    for name, v in [("minutes", g["total_minutes"].sum()), ("goals", g["goals"].sum()), ("assists", g["assists"].sum()),
                    ("seasons", g.size())]:
        new[f"career_{name}"] = d["tm"].map(v).fillna(0)
    new["career_best_goals"] = d["tm"].map(g["goals"].max())
    return pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)


def season_table(eu, first) -> pd.DataFrame:
    """One row per player in the top five leagues for the season starting in `first`."""
    tag = f"{first}-{str(first + 1)[-2:]}"
    j = js_object(read(eu, f"players-{tag}.js"), f'["{tag.replace("-", "/")}"] = ')
    n = len(j["fields"])
    e = pd.DataFrame([r + [None] * (n - len(r)) for r in j["rows"]], columns=j["fields"])
    e["pos"] = e["pos"].map(lambda i: j["lookups"]["pos"][int(i)] if pd.notna(i) else "")
    return e


def availability_log(pl, d) -> pd.DataFrame:
    """Add today's injury list to the log and return it as one row per (update, unavailable player)."""
    path = LIVE / "availability.csv"
    log = pd.read_csv(path, keep_default_na=False)
    taken = pd.Timestamp(json.loads(read(pl, "manifest.json"))["exported_at"])
    taken = (taken.tz_localize("UTC") if taken.tzinfo is None else taken.tz_convert("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    if taken[:10] not in set(log["taken_at"].str[:10]):
        out = " ".join(f"{i}:{s}" for i, s in sorted(zip(d["player_id"], d["status"])) if s != "a")
        log = pd.concat([log, pd.DataFrame([{"taken_at": taken, "unavailable": out}])]).sort_values("taken_at")
        log.to_csv(path, index=False)
    return log


def missed_games(gw, log, cutoff) -> pd.DataFrame:
    """Explain every game without minutes, using only injury lists known by the day after `cutoff`.
    out     injured, suspended, ineligible or doubtful around the game
    unused  fit, but did not get on
    unclear before the first list, with no unbroken absence leading to a known injury"""
    log = log[log["taken_at"] < (pd.Timestamp(cutoff) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")]
    times = pd.to_datetime(log["taken_at"], utc=True).tolist()
    lists = [dict(x.split(":") for x in row.split()) for row in log["unavailable"]]
    g = gw[gw["kickoff_time"] < cutoff].sort_values("kickoff_time")
    why = {}
    for pid, z in g.groupby("element"):
        key, reasons = str(pid), []
        for kick, minutes in zip(pd.to_datetime(z["kickoff_time"], utc=True), z["minutes"]):
            before = [i for i, t in enumerate(times) if pd.Timedelta(0) <= kick - t <= pd.Timedelta(days=14)]
            after = [i for i, t in enumerate(times) if pd.Timedelta(0) < t - kick <= pd.Timedelta(days=5)]
            if minutes > 0:
                reasons.append("played")
            elif (before and key in lists[before[-1]]) or (after and lists[after[0]].get(key, "d") != "d"):
                reasons.append("out")
            else:
                reasons.append("unused" if before else "unclear")
        # Already injured on the first list: the unbroken absence leading up to it counts as injury too.
        if lists and key in lists[0]:
            early = [i for i, k in enumerate(pd.to_datetime(z["kickoff_time"], utc=True)) if k < times[0]]
            for i in reversed(early):
                if reasons[i] == "played":
                    break
                reasons[i] = "out"
        for i in range(len(reasons) - 2, -1, -1):
            if reasons[i] == "unclear" and reasons[i + 1] == "out":
                reasons[i] = "out"
        why[pid] = pd.Series(reasons).value_counts()
    m = pd.DataFrame(why).T.reindex(columns=["played", "out", "unused", "unclear"]).fillna(0)
    m["out_now"] = [int(bool(lists) and lists[-1].get(str(p), "d") != "d") for p in m.index]
    return m.astype(int).rename(columns={c: f"games_{c}" for c in ("played", "out", "unused", "unclear")})


def last_big_update(snaps):
    """Transfermarkt revises a league in one go. Find the latest snapshot where at least 20% of values moved,
    and the snapshot just before it."""
    days = list(snaps.columns)
    for prev, day in reversed(list(zip(days, days[1:]))):
        both = snaps[[prev, day]].dropna()
        if len(both) and (both[prev] != both[day]).mean() >= 0.20:
            return day, prev
    return days[0], None


def features(d, gw, log, cutoff) -> pd.DataFrame:
    """What was known on `cutoff`: only matches that kicked off before it are counted."""
    q = gw[gw["kickoff_time"] < cutoff]
    team = q.groupby("element")["team"].last()
    games = q.groupby("team")["fixture_id"].nunique()
    s = q.groupby("element")[["minutes", "starts"] + GW_STATS].sum()
    f = missed_games(gw, log, cutoff)
    n = f[["games_played", "games_out", "games_unused", "games_unclear"]].sum(axis=1)
    fit = (n - f["games_out"]).where(lambda v: v > 0)            # blank if he has not been available at all
    f["min_share"], f["start_share"] = s["minutes"] / (90 * fit), s["starts"] / fit
    f["out_share"], f["unused_share"] = f["games_out"] / n, (f["games_unused"] + f["games_unclear"]) / n
    for c in GW_STATS:
        # Padding pulls small samples to zero. It grows with the season, so October and December compare fairly.
        f[f"{c}_90"] = s[c] / (s["minutes"] / 90 + team.map(games) / 4)
    res = q.drop_duplicates(["team", "fixture_id"])
    f["team_ppg"] = team.map(res["result"].map({"W": 3, "D": 1, "L": 0}).groupby(res["team"]).mean())
    x = d.join(f, on="player_id")
    day = pd.Timestamp(cutoff[:10])
    x["age"] = (day - pd.to_datetime(x["date_of_birth"])).dt.days / 365.25
    x["contract"] = (pd.to_datetime(x["contract_until"]) - day).dt.days / 365.25
    x["log_prior"] = np.log(x["prior"])
    x["change_1y"] = np.log(x["prior"] / x["prior_1y"])
    x["from_peak"] = x["log_prior"] - np.log(x["peak"])
    x["log_fee"] = np.log(x["fee"].where(x["fee"] > 0))
    x["fee_vs_prior"] = x["log_fee"] - x["log_prior"]
    x["team_value"] = np.log(x.groupby("team")["prior"].transform("median"))
    x["fpl_price"] = x["price"] - x["cost_change_start"]
    x["years_from_25"] = (x["age"] - 25).abs()
    x["young_minutes"] = (24 - x["age"]).clip(lower=0) * x["h1_min"].fillna(0)
    for k in set(ROLE.values()):
        x[f"r_{k}"] = (x["role"] == k).astype(int)
    for k in POSITION:
        x[f"p_{k}"] = (x["position"] == k).astype(int)
    return x


# ------------------------------------------------------------------ prices
def forest(leaf=4):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         RandomForestRegressor(n_estimators=400, max_features=0.4, min_samples_leaf=leaf,
                                               random_state=42, n_jobs=-1))


def boosted():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         GradientBoostingRegressor(n_estimators=350, learning_rate=0.04, max_depth=4, subsample=0.6,
                                                   max_features=0.3, min_samples_leaf=5, random_state=42))


def widen(pred, truth, rows):
    """Models squeeze everyone towards the average, which underprices stars most. Undo half of that squeeze
    (undoing all of it made the overall error worse). `rows` holds the players the correction is learned from."""
    p, t = np.log(pred[rows]), np.log(truth[rows])
    slope = 1 + 0.5 * (t.std() / p.std() - 1)
    return lambda x: np.exp(t.mean() + slope * (np.log(x) - p.mean()))


def widened(test, live, truth):
    out = test.copy()
    for a, b in KFold(10, shuffle=True, random_state=1).split(test):
        out.iloc[b] = widen(test, truth, test.index[a])(test.iloc[b])
    return out, widen(test, truth, test.index)(live)


def blind_prices(then, now, cols, start=None, repeats=3, model=forest):
    """Train on `then` (state on the day of the Transfermarkt update); price everyone in `then` and `now`.
    A player with a known value is only ever priced by models trained without him."""
    base = pd.Series(0.0, then.index) if start is None else np.log(then[start])
    base_now = pd.Series(0.0, now.index) if start is None else np.log(now[start])
    known = then["tm_updated"].notna() & base.notna()
    train, y = then[known], (np.log(then["tm_updated"]) - base)[known]
    test, live, hits = pd.Series(0.0, train.index), pd.Series(0.0, now.index), pd.Series(0, now.index)
    for seed in range(repeats):
        for a, b in KFold(10, shuffle=True, random_state=seed).split(train):
            m = model().fit(train[cols].iloc[a], y.iloc[a])
            test.iloc[b] += m.predict(train[cols].iloc[b]) / repeats
            own = now.index.isin(train.index[b]) | ~now.index.isin(train.index)
            live[own] += m.predict(now.loc[own, cols])
            hits[own] += 1
    return np.exp(test + base[known]), np.exp(live / hits + base_now)


def accuracy(pred, truth) -> dict:
    miss = (pred - truth).abs()
    rel = miss / truth
    return {"players": int(len(truth)), "mae": float(miss.mean()), "median_miss_pct": float(rel.median() * 100),
            "within_10_pct": float((rel <= 0.10).mean() * 100), "within_20_pct": float((rel <= 0.20).mean() * 100),
            "within_30_pct": float((rel <= 0.30).mean() * 100)}


def autumn_history() -> pd.DataFrame:
    """Past seasons as they looked on 31 October, with the value at the end of that season.

    valuation_history.csv only holds players who went on to have an official forecast, so using all of it would
    train on future success. A player counts for season s only if an EARLIER season already qualified him."""
    h = pd.read_csv(APP / "valuation_history.csv", parse_dates=["date"]).sort_values("date")
    m = pd.read_csv(P / "master_player_season_dataset.csv").drop_duplicates("player_id").set_index("player_id")
    first = pd.read_csv(APP / "forecasts.csv").groupby("player_id")["season"].min()
    rows = []
    for pid, z in h.groupby("player_id"):
        def at(day):
            seen = z.loc[z["date"] <= day, "value_eur"]
            return seen.iloc[-1] if len(seen) else np.nan
        for s in range(int(first[pid]) + 1, SEASON):
            before, after = z[z["date"] <= f"{s}-10-31"], z[(z["date"] > f"{s}-10-31") & (z["date"] <= f"{s + 1}-07-31")]
            stale = before.empty or (pd.Timestamp(f"{s}-10-31") - before["date"].iloc[-1]).days > 330
            if stale or after.empty:
                continue
            info = m.loc[pid]
            rows.append({"season": s, "value": before["value_eur"].iloc[-1], "end": after["value_eur"].iloc[-1],
                         "summer": at(f"{s}-07-31"), "peak": before["value_eur"].max(),
                         "age": (pd.Timestamp(f"{s}-10-31") - pd.Timestamp(info["date_of_birth"])).days / 365.25,
                         "group": info["position"]})
    return end_features(pd.DataFrame(rows))


def end_features(x):
    x = x.copy()
    x["log_value"] = np.log(x["value"])
    x["since_summer"] = np.log(x["value"] / x["summer"])
    x["from_peak"] = np.log(x["value"] / x["peak"])
    for g in ["Attack", "Midfield", "Defender", "Goalkeeper"]:
        x[f"pos_{g}"] = (x["group"] == g).astype(int)
    return x


def end_of_season(now):
    def fit_predict(a, b):
        return b["value"] * np.exp(forest(10).fit(a[END], np.log(a["end"] / a["value"])).predict(b[END]))
    h = autumn_history()
    folds = [h[h["season"] == s].assign(pred=fit_predict(h[h["season"] < s], h[h["season"] == s]))
             for s in range(2023, SEASON)]
    back = pd.concat(folds)
    by = {str(s): {"mae": float((g["pred"] - g["end"]).abs().mean()), "no_change_mae": float((g["value"] - g["end"]).abs().mean())}
          for s, g in back.groupby("season")}
    test = {"rows": int(len(back)), "by_season": by, "mae": float((back["pred"] - back["end"]).abs().mean()),
            "no_change_mae": float((back["value"] - back["end"]).abs().mean()),
            "median_miss_pct": float(((back["pred"] - back["end"]).abs() / back["end"]).median() * 100)}
    group = {"GKP": "Goalkeeper", "DEF": "Defender", "MID": "Midfield", "FWD": "Attack"}
    x = pd.DataFrame({"value": now["tm_value"].fillna(now["price_now"]), "age": now["age"].fillna(now["age"].median()),
                      "group": now["position"].map(group)})
    x["summer"] = now["summer"].fillna(x["value"])
    x["peak"] = np.fmax(now["peak"], x["value"])
    x = end_features(x)
    band = pd.cut(back["age"], AGE_EDGES, labels=False)
    q = np.log(back["end"] / back["pred"]).groupby(band).quantile([0.1, 0.9]).unstack()
    b = pd.cut(x["age"], AGE_EDGES, labels=False)
    pred = fit_predict(h, x)
    return pred, pred * np.exp(b.map(q[0.1])), pred * np.exp(b.map(q[0.9])), test


# ------------------------------------------------------------------ percentiles against Europe
def europe_this_season(eu, roles):
    e = season_table(eu, SEASON)
    pos = e["pos"]
    raw = pd.Series([roles.get((norm(a), int(b) if pd.notna(b) else 0)) for a, b in zip(e["player"], e["born"])])
    e["role"] = raw.map(ROLE)
    e.loc[pos.eq("GK"), "role"] = "Goalkeeper"
    e = e[(e["min"] >= MIN_MINUTES) & e["role"].notna()]
    per90 = lambda c: e[c].fillna(0) / e["min"] * 90
    gk = e["role"].eq("Goalkeeper")
    return pd.DataFrame({"role": e["role"], "goals": per90("gls"), "assists": per90("ast"), "shots_on_target": per90("sot"),
                         "saves_pct": (e["saves"] / e["sota"] * 100).where(gk), "conceded": per90("ga").where(gk),
                         "clean_sheets": (e["cs"] / e["gk_mp"] * 100).where(gk)})


def percentiles(d, gw, live, ref, live_label="this season"):
    played = gw[gw["minutes"] > 0]
    sheets = played.assign(kept=(played["goals_conceded"] == 0) & (played["minutes"] >= 60)).groupby("element")["kept"].mean() * 100
    rows = []
    for r in d[(d["opta_mins_played"] >= MIN_MINUTES)].itertuples():
        for key in ROLE_METRICS[r.role]:
            label, col, group, up = METRICS[key]
            v = sheets.get(r.player_id, np.nan) if col is None else getattr(r, col)
            if pd.isna(v):
                continue
            v = v if key in RATES else v / r.opta_mins_played * 90
            peers = (live if group == "live" else ref).query("role == @r.role")[key].dropna()
            below, same = (peers < v).mean(), np.isclose(peers, v).mean()
            pct = (below + same / 2) * 100
            rows.append({"player_id": r.player_id, "metric": key, "label": label, "value": round(v, 3),
                         "percentile": round(pct if up else 100 - pct, 1), "peers": len(peers),
                         "compared_with": live_label if group == "live" else "2025/26"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ track record
def save_gaps(out, taken, update):
    """Add this week's prices to the history. A date that is already saved is left exactly as it was."""
    path = LIVE / "gap_history.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and taken in set(old["saved_on"]):
        return old
    week = out[out["tm_value"].notna()].assign(saved_on=taken, update_date=update)
    cols = ["saved_on", "update_date", "player_id", "name", "team", "minutes", "tm_value", "price_stats", "price_now"]
    new = pd.concat([old, week[cols]], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def track_record(history, latest, update) -> list:
    """For each later Transfermarkt update: did values move the way the earlier gaps pointed?
    Uses the first list saved after the previous update, so it was made as far ahead as possible."""
    h = history[(history["update_date"] < update) & (history["saved_on"] < update)]
    if h.empty:
        return []
    h = h[h["update_date"] == h["update_date"].max()]
    h = h[h["saved_on"] == h["saved_on"].min()]
    h = h.assign(new=h["player_id"].map(latest)).dropna(subset=["new"])
    if h.empty:
        return []
    gap = h["price_stats"] / h["tm_value"] - 1
    moved = h["new"] / h["tm_value"] - 1
    played = h["minutes"] >= MIN_MINUTES
    groups = {}
    for name, rows in [("stats_above", played & (gap >= GAP)), ("in_line", played & (gap.abs() < GAP)),
                       ("stats_below", played & (gap <= -GAP))]:
        m = moved[rows]
        groups[name] = {"players": int(len(m)), "rose_pct": float((m > 0).mean() * 100) if len(m) else None,
                        "fell_pct": float((m < 0).mean() * 100) if len(m) else None,
                        "average_change_pct": round(float(m.mean() * 100), 6) if len(m) else None}
    return [{"saved_on": h["saved_on"].iloc[0], "update_date": update, "players": int(len(h)), "groups": groups,
             "predicted_mae": float((h["price_now"] - h["new"]).abs().mean()),
             "no_change_mae": float((h["tm_value"] - h["new"]).abs().mean())}]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pl", default=PL_URL, help="pl-catalogue season folder (URL or local path)")
    ap.add_argument("--eu", default=EU_URL, help="football-player-stats data folder (URL or local path)")
    a = ap.parse_args()

    a.eu = europe_source(a.eu)
    d, roles = load_players(a.pl, a.eu)
    value_date = d.attrs["value_date"]
    gw = table(a.pl, "gws/merged_gw.csv").merge(table(a.pl, "fixtures.csv")[["fixture_id", "kickoff_time", "finished"]], on="fixture_id")
    gw = gw[gw["finished"] == 1]
    last_match = gw["kickoff_time"].max()

    log = availability_log(a.pl, d)
    then = features(d, gw, log, f"{d.attrs['update']}T00:00:00Z")      # what was known when Transfermarkt updated
    tomorrow = pd.Timestamp(last_match) + pd.Timedelta(days=1)
    now = features(d, gw, log, tomorrow.strftime("%Y-%m-%dT00:00:00Z"))

    test, price = blind_prices(then, now, FULL, start="prior")
    test_np, price_np = blind_prices(then, now, NO_PRIOR, model=boosted)
    test_st, price_st = blind_prices(then, now, STATS_PAST, model=boosted)
    test_st, price_st = widened(test_st, price_st, then["tm_updated"])
    no_prior = now["prior"].isna()
    now["price_now"] = price.where(~no_prior, price_np)
    now["price_stats"] = price_st
    now["method"] = np.where(no_prior, "no earlier value", "full")

    truth = then["tm_updated"]
    rough = test_np
    stars = truth[test_st.index] >= 60e6
    moved = then.loc[test.index, "prior"] != truth[test.index]
    metrics = {
        "value_date": value_date, "update_date": d.attrs["update"], "last_match": last_match[:10], "players": int(len(d)),
        "test_price": accuracy(test, truth[test.index]),
        "test_old_value": accuracy(then.loc[test.index, "prior"], truth[test.index]),
        "test_price_moved": accuracy(test[moved], truth[test.index][moved]),
        "test_old_value_moved": accuracy(then.loc[test.index, "prior"][moved], truth[test.index][moved]),
        "test_no_earlier_value": accuracy(rough, truth[rough.index]),
        "test_stats_only": accuracy(test_st, truth[test_st.index]),
        "test_stats_only_stars": {"share_of_real_value_pct": float(test_st[stars].sum() / truth[test_st.index][stars].sum() * 100),
                                  **accuracy(test_st[stars], truth[test_st.index][stars])},
    }
    for name, t in [("full", test), ("no earlier value", rough)]:
        lo, hi = np.log(truth[t.index] / t).quantile([0.1, 0.9])
        rows = now["method"] == name
        now.loc[rows, "price_low"], now.loc[rows, "price_high"] = now["price_now"] * np.exp(lo), now["price_now"] * np.exp(hi)
    now["price_end"], now["end_low"], now["end_high"], metrics["test_end_of_season"] = end_of_season(now)

    live_label = "this season" if a.eu.startswith("http") else f"this season to {EU_COPY_DATE}"
    pc = percentiles(d, gw, europe_this_season(a.eu, roles), pd.read_csv(LIVE / "europe_2025_26_reference.csv"), live_label)
    metrics["europe_source"] = "online" if a.eu.startswith("http") else f"copy from {EU_COPY_DATE} 2026"
    now["rating"] = now["player_id"].map(pc.groupby("player_id")["percentile"].mean())
    now["minutes"] = now["player_id"].map(gw.groupby("element")["minutes"].sum()).fillna(0).astype(int)
    metrics["rated_players"] = int(now["rating"].notna().sum())

    assert now["price_now"].notna().all() and not now["player_id"].duplicated().any()
    assert (now["price_low"] <= now["price_now"]).all() and (now["price_now"] <= now["price_high"]).all()
    now["position"] = now["position"].map(POSITION)
    # Show the official Premier League (Opta) goals and assists. pl-catalogue's season_goals/season_assists are
    # Fantasy Premier League counts, which also credit e.g. winning a penalty or a shot that is saved and scored.
    official = d.set_index("player_id")
    for col in ("goals", "assists"):
        now[f"season_{col}"] = now["player_id"].map(official[f"opta_{col}"]).fillna(now[f"season_{col}"]).astype(int)
    cols = ["player_id", "name", "team", "position", "role", "age", "minutes", "season_goals", "season_assists", "tm_value",
            "prior", "price_now", "price_low", "price_high", "price_stats", "price_end", "end_low", "end_high", "rating", "method",
            "games_played", "games_out", "games_unused", "games_unclear", "status", "news"]
    out = now[cols].sort_values("price_now", ascending=False)
    money = [c for c in cols if c.startswith(("price", "end"))]
    out[money] = out[money].round(-3)
    out.round({"age": 1, "rating": 1}).to_csv(APP / "live_players.csv", index=False)
    pc.to_csv(APP / "live_percentiles.csv", index=False)
    known = then["tm_updated"].notna()
    hurt = then.loc[known & (then["out_share"] >= 0.3)].index.intersection(test_st.index)
    metrics["test_stats_only_injured"] = {"share_of_real_value_pct": float(test_st[hurt].sum() / truth[hurt].sum() * 100),
                                          **accuracy(test_st[hurt], truth[hurt])}
    # Checked results are kept for good; a new one is added after each Transfermarkt update.
    taken = log["taken_at"].max()[:10]
    history = save_gaps(out, taken, d.attrs["update"])
    path = APP / "live_metrics.json"
    done = json.loads(path.read_text(encoding="utf-8")).get("track_record", []) if path.exists() else []
    if d.attrs["update"] not in {r["update_date"] for r in done}:
        done += track_record(history, d.set_index("player_id")["tm_updated"], d.attrs["update"])
    metrics["track_record"] = done
    metrics["saved_lists"] = {"count": int(history["saved_on"].nunique()), "first": history["saved_on"].min(),
                              "latest": history["saved_on"].max()}
    (APP / "live_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
