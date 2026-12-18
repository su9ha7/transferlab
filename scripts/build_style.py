"""
How each current Premier League player's playing style has changed, season by season.

Run:  python scripts/build_style.py              add this season (the weekly job does this)
      python scripts/build_style.py --history    also rebuild the past seasons 2020/21 to 2025/26

A style fingerprint is 15 per-90 numbers (shots, crosses, tackles, ...), each turned into a percentile against all
Premier League outfield players with 900+ minutes in the same season and from the same data source. Percentiles,
not raw numbers, because three sources cover the seasons and they count some actions differently; a rank within one
source cancels most of that.

    2020/21 - 2023/24   Premier League site stats (Opta)            data/processed/ml_ready_dataset_per90_enriched.csv
    2024/25 - 2025/26   SofaScore, all top-five leagues             github.com/m-mahadi/top5-football-dataset
    2026/27             The Analyst / Opta via pl-catalogue        github.com/oladeeayo/pl-catalogue (weekly)

Seasons abroad are ranked against that season's Premier League players, so a move between leagues shows up.

Change between two seasons is only called real when it is bigger than chance allows:
  - match-to-match luck: each count is redrawn 300 times (Poisson; binomial for pass accuracy) to see how far its
    percentile moves by chance, which is large for few minutes and small for a full season;
  - a change of data source: 2024/25 exists in both the Premier League and SofaScore data, so the same player's two
    fingerprints for the same matches show how much a source change alone moves each percentile.
"""
import argparse
import warnings
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from update_live import norm

ROOT = Path(__file__).resolve().parents[1]
P, APP, LIVE = ROOT / "data" / "processed", ROOT / "data" / "app", ROOT / "data" / "live"
PL_URL = "https://raw.githubusercontent.com/oladeeayo/pl-catalogue/main/data/2026-27"
TOP5_URL = "https://raw.githubusercontent.com/m-mahadi/top5-football-dataset/main/data/master/player_seasons.csv"
SEASON = "2026/27"
PL = "Premier League"
POP_MINUTES = 900            # a full season; the current season uses POP_MINUTES * share of matches played
SHOW_MINUTES = 450           # fewer minutes than this and a season is too noisy to show
DRAWS = 300
REAL_DIMS = 3                # a season-to-season change is called real when at least 3 of the 15 numbers moved
                             # beyond chance; with 5% false alarms per number, luck alone does that about 4% of the time
PEN_XG = 0.79                # Opta and SofaScore value a penalty at about 0.79 xG

# key, label, group, how chance is simulated ("count", or ("rate", count it depends on), or "share")
DIMS = [
    ("np_shots", "Shots (no penalties)", "Shooting", "count"),
    ("np_xg", "Expected goals (no penalties)", "Shooting", ("rate", "np_shots")),
    ("offsides", "Offsides", "Shooting", "count"),
    ("chances", "Chances created", "Creating", "count"),
    ("xa", "Expected assists", "Creating", ("rate", "chances")),
    ("crosses", "Accurate crosses", "Creating", "count"),
    ("passes", "Passes completed", "Passing", "count"),
    ("pass_pct", "Pass accuracy", "Passing", "share"),
    ("tackles", "Tackles", "Defending", "count"),
    ("interceptions", "Interceptions", "Defending", "count"),
    ("clearances", "Clearances", "Defending", "count"),
    ("recoveries", "Ball recoveries", "Defending", "count"),
    ("aerials", "Aerial duels won", "Duels", "count"),
    ("ground", "Ground duels won", "Duels", "count"),
    ("fouls", "Fouls committed", "Duels", "count"),
]
KEYS = [d[0] for d in DIMS]
COUNTS = [k for k in KEYS if k != "pass_pct"] + ["pass_att"]

# Names for the style clusters. Each name says which numbers should be high (+) or low (-) at its centre; fitted
# centres are matched one-to-one to the names that describe them best, so a refit cannot swap the labels.
ARCHETYPES = {
    "Penalty-box striker": {"np_shots": 1, "np_xg": 1, "offsides": 1, "passes": -1, "tackles": -1},
    "Attacking creator": {"chances": 1, "xa": 1, "np_shots": 1, "tackles": -1, "clearances": -1},
    "All-action runner": {"tackles": 1, "ground": 1, "fouls": 1, "chances": 1, "passes": -1},
    "Deep playmaker": {"passes": 1, "pass_pct": 1, "chances": 1, "crosses": 1, "recoveries": 1},
    "Ball-winning midfielder": {"tackles": 1, "interceptions": 1, "recoveries": 1, "passes": 1, "np_shots": -1},
    "Crossing full-back": {"crosses": 1, "tackles": 1, "interceptions": 1, "np_shots": -1, "np_xg": -1},
    "Ball-playing centre-back": {"passes": 1, "pass_pct": 1, "clearances": 1, "aerials": 1, "ground": -1,
                                 "chances": -1},
    "Stopper centre-back": {"clearances": 1, "aerials": 1, "interceptions": 1, "pass_pct": -1, "chances": -1},
}


def read(base, name=None):
    url = f"{base}/{name}" if name else base
    if url.startswith("http"):
        with urllib.request.urlopen(url, timeout=120) as r:
            return pd.read_csv(io.BytesIO(r.read()), low_memory=False)
    return pd.read_csv(url, low_memory=False)


ALIASES = {"manchester utd": "man utd", "manchester united": "man utd", "manchester city": "man city",
           "nott m forest": "forest", "nottingham forest": "forest", "nottingham": "forest",
           "tottenham hotspur": "spurs", "tottenham": "spurs", "wolverhampton wanderers": "wolves",
           "sheffield utd": "sheffield united"}
DROP = {"fc", "afc", "united", "city", "town", "hotspur", "and", "hove", "albion", "wanderers"}


def club(team) -> str:
    """One spelling per club across the three sources (Man Utd / Manchester Utd / Manchester United)."""
    s = " ".join("".join(c if c.isalnum() else " " for c in str(team).lower()).split())
    s = ALIASES.get(s, s)
    return s if s in ALIASES.values() else " ".join(w for w in s.split() if w not in DROP) or s


def link(cat, col):
    """Our player_id by another site's id (only players in this season's squads)."""
    c = cat.dropna(subset=[col]).drop_duplicates(col)
    return pd.Series(c["player_id"].to_numpy(), index=c[col].astype("int64"))


def by_name(cat, names, born):
    """Fallback when a player has no id for that site: same name (any spelling the catalogue has) and birth year,
    and only one such player."""
    year = pd.to_datetime(cat["date_of_birth"], errors="coerce").dt.year
    book = {}
    for pid, y, *spellings in zip(cat["player_id"], year, cat["first_name"] + " " + cat["second_name"],
                                  cat["full_name"], cat["known_name"], cat["web_name"]):
        for n in {norm(x) for x in spellings if isinstance(x, str)}:
            book.setdefault((n, y), set()).add(pid)
    found = [book.get((norm(n), b), set()) for n, b in zip(names, born)]
    return pd.Series([next(iter(f)) if len(f) == 1 else np.nan for f in found], index=names.index)


def frame(src, **cols):
    out = pd.DataFrame(cols)
    out["source"] = src
    out[COUNTS] = out[COUNTS].fillna(0).clip(lower=0)
    return out


def from_pl_site(cat):
    """2020/21-2024/25, Premier League site season totals (Opta). Missing counts mean none."""
    a = pd.read_csv(P / "ml_ready_dataset_per90_enriched.csv", low_memory=False)
    a = a[(a["position"] != "Goalkeeper") & a["pl_timePlayed"].notna()]
    g = lambda c: a[c].fillna(0)
    pens = g("pl_penaltiesTaken")
    tm = link(cat, "key_transfermarkt")
    passes = g("pl_successfulShortPasses") + g("pl_successfulLongPasses")
    clubs = pd.read_csv(P / "player_season_club_features.csv").set_index(["player_id", "season"])["club_name"]
    team = pd.Series([clubs.get(k) for k in zip(a["player_id"], a["season"])], index=a.index).fillna(a["team"])
    team = team.str.replace(r"^AFC |\s+FC$", "", regex=True)
    return frame("Premier League site (Opta)",
                 key="tm" + a["player_id"].astype(str), pid=a["player_id"].astype("int64").map(tm), name=a["player_name"],
                 season=a["season"].map(lambda s: f"{s}/{str(s + 1)[-2:]}"), league=PL, team=team,
                 minutes=a["pl_timePlayed"], np_shots=g("pl_totalShots") - pens,
                 np_xg=g("pl_expectedGoals") - PEN_XG * pens, offsides=g("pl_offsides"),
                 chances=g("pl_keyPassesAttemptAssists"), xa=g("pl_expectedAssists"),
                 crosses=g("pl_successfulCrossesOpenPlay"), passes=passes,
                 pass_att=passes + g("pl_totalUnsuccessfulPassesExclCrossesAndCorners"),
                 tackles=g("pl_totalTackles"), interceptions=g("pl_interceptions"),
                 clearances=g("pl_totalClearances"), recoveries=g("pl_recoveries"), aerials=g("pl_aerialDuelsWon"),
                 ground=g("pl_groundDuelsWon"), fouls=g("pl_totalFoulsConceded"))


def from_sofascore(cat, url):
    """2024/25-2025/26, SofaScore league-season totals for the top five leagues (a mid-season move within one
    league is one row there, repeated for each club)."""
    m = read(url)
    m = m[m["ss_player_id"].notna() & (m["pos"].fillna("") != "GK") & m["ss_minutesPlayed"].notna()]
    by = ["ss_player_id", "season", "league"]
    teams = m.groupby(by)["team"].agg(lambda t: " / ".join(dict.fromkeys(t)))
    league_min = m.groupby(by)["playing_time_min"].sum()
    m = m.drop_duplicates(by).copy()
    m["team"] = [teams[k] for k in zip(*(m[c] for c in by))]
    # A player who changed league mid-season has one SofaScore line copied onto both leagues; it belongs to the
    # league whose FBref minutes match its minutes
    m["miss"] = (np.array([league_min[k] for k in zip(*(m[c] for c in by))]) - m["ss_minutesPlayed"]).abs()
    m = m.sort_values("miss").drop_duplicates(["ss_player_id", "season"])
    g = lambda c: m[c].fillna(0)
    pens = g("ss_penaltiesTaken")
    ss = link(cat, "key_sofascore")
    pid = m["ss_player_id"].astype("int64").map(ss)
    pid = pid.fillna(by_name(cat, m["player"], m["born"]))
    return frame("SofaScore",
                 key="ss" + m["ss_player_id"].astype(int).astype(str), pid=pid,
                 name=m["player"], season=m["season"].map(lambda s: f"20{str(s)[:2]}/{str(s)[2:]}"),
                 league=m["league"].str.split("-", n=1).str[1], team=m["team"], minutes=m["ss_minutesPlayed"],
                 np_shots=g("ss_totalShots") - pens, np_xg=g("ss_expectedGoals") - PEN_XG * pens,
                 offsides=g("ss_offsides"), chances=g("ss_keyPasses"), xa=g("ss_expectedAssists"),
                 crosses=g("ss_accurateCrosses"), passes=g("ss_accuratePasses"), pass_att=g("ss_totalPasses"),
                 tackles=g("ss_tackles"), interceptions=g("ss_interceptions"), clearances=g("ss_clearances"),
                 recoveries=g("ss_ballRecovery"), aerials=g("ss_aerialDuelsWon"), ground=g("ss_groundDuelsWon"),
                 fouls=g("ss_fouls"))


def from_opta(cat):
    """This season, Opta season totals from pl-catalogue."""
    c = cat[(cat["position"] != "GKP") & (cat["opta_mins_played"] > 0)]
    g = lambda k: c[f"opta_{k}"].fillna(0)
    return frame("Opta (The Analyst)",
                 key="pl" + c["player_id"].astype(str), pid=c["player_id"], name=c["web_name"], season=SEASON,
                 league=PL, team=c["team"], minutes=c["opta_mins_played"], np_shots=g("np_shots"),
                 np_xg=g("np_xg"), offsides=g("offsides"), chances=g("chances_created"), xa=g("xa"),
                 crosses=g("successful_op_crosses"), passes=g("successful_passes"), pass_att=g("passes"),
                 tackles=g("tackles"), interceptions=g("interceptions"), clearances=g("clearances"),
                 recoveries=g("recoveries"), aerials=g("aerial_duels_won"), ground=g("ground_duels_won"),
                 fouls=g("fouls_commited"))


def rates(counts, minutes):
    """Per-90 numbers (pass accuracy as a percentage). counts: dict key -> array with a trailing draw axis or not."""
    m = minutes / 90
    out = {k: counts[k] / m for k in KEYS if k != "pass_pct"}
    att = counts["pass_att"]
    out["pass_pct"] = np.divide(counts["passes"], att, out=np.full(np.shape(att), np.nan, float), where=att > 0) * 100
    return out


def draws(d, rng):
    """DRAWS chance versions of each row's season: same player, same minutes, different luck."""
    c = {k: d[k].to_numpy(float) for k in COUNTS}
    out = {}
    for key, *_, how in DIMS:
        if how == "count":
            out[key] = rng.poisson(c[key][:, None], (len(d), DRAWS))
        elif how == "share":
            continue
        else:                                        # xG or xA: same quality per shot/chance, luck in how many
            n = c[how[1]]
            per = np.divide(c[key], n, out=np.zeros_like(n), where=n > 0)
            out[key] = rng.poisson(n[:, None], (len(d), DRAWS)) * per[:, None]
    att = np.round(c["pass_att"]).astype(int)
    p = np.divide(c["passes"], c["pass_att"], out=np.zeros(len(d)), where=att > 0).clip(0, 1)
    sims = {k: v / (d["minutes"].to_numpy(float)[:, None] / 90) for k, v in out.items()}
    made = rng.binomial(att[:, None], p[:, None], (len(d), DRAWS))     # accuracy: luck in how many passes land
    sims["pass_pct"] = np.where(att[:, None] > 0, made / np.maximum(att, 1)[:, None] * 100, np.nan)
    return sims


def percentile(values, population):
    """Share of the population below each value, ties counted half, 0-100."""
    pop = np.sort(population[~np.isnan(population)])
    lo, hi = np.searchsorted(pop, values, "left"), np.searchsorted(pop, values, "right")
    return np.where(np.isnan(values), np.nan, (lo + hi) / 2 / len(pop) * 100)


def fingerprints(d, min_pop, rng):
    """Percentile and chance spread of every dimension, ranked within each source and season."""
    out = []
    for (src, season), g in d.groupby(["source", "season"], sort=False):
        g = g.copy()
        r = rates({k: g[k].to_numpy(float) for k in COUNTS}, g["minutes"].to_numpy(float))
        pop = ((g["league"] == PL) & (g["minutes"] >= min_pop[season])).to_numpy()
        sims = draws(g, rng)
        for k in KEYS:
            g[f"p90_{k}"] = r[k]
            g[f"pct_{k}"] = percentile(r[k], r[k][pop])
            sd = np.nanstd(percentile(sims[k].ravel(), r[k][pop]).reshape(sims[k].shape), axis=1)
            # A count of 0 (or very few) has no spread in a Poisson redraw, yet the true rate need not be 0. Floor the
            # spread at what one more event would do to his percentile (for xG and xA: one more average shot/chance).
            how = dict((x[0], x[3]) for x in DIMS)[k]
            if how != "share":
                m90 = g["minutes"].to_numpy(float) / 90
                one = (1 if how == "count" else np.nanmedian(np.divide(g[k], g[how[1]]).where(g[how[1]] > 0))) / m90
                sd = np.maximum(sd, percentile(r[k] + one, r[k][pop]) - g[f"pct_{k}"].to_numpy())
            g[f"sd_{k}"] = sd
        g["in_population"] = pop
        g["population"] = int(pop.sum())
        out.append(g)
    return pd.concat(out, ignore_index=True)


def calibrate(pl_base, rng):
    """Luck between matches is bigger than a pure Poisson draw: opponents, score and team-mates vary too. Check:
    split this season's matches into odd and even gameweeks, rank each half, and compare how far the two halves of
    the same player differ with what the Poisson model predicts. The ratio (about 2-2.5) widens every band."""
    g = read(pl_base, "gws/merged_gw.csv")
    g = g[g["position"] != "GKP"].assign(half=lambda x: x["gw"] % 2)
    stats = {"tackles": "Tackles", "recoveries": "Ball recoveries",
             "clearances_blocks_interceptions": "Clearances, blocks and interceptions"}
    h = g.groupby(["element", "half"])[["minutes", *stats]].sum().unstack("half")
    h = h[(h["minutes"][0] >= SHOW_MINUTES) & (h["minutes"][1] >= SHOW_MINUTES)]
    ratios = {}
    for stat in stats:
        pct, var = [], 0.0
        for k in (0, 1):
            n, m = h[stat][k].to_numpy(float), h["minutes"][k].to_numpy(float) / 90
            pct.append(percentile(n / m, n / m))
            sim = rng.poisson(n[:, None], (len(h), DRAWS)) / m[:, None]
            var = var + np.std(percentile(sim.ravel(), n / m).reshape(sim.shape), axis=1) ** 2
        ratios[stats[stat]] = round(float(np.var(pct[0] - pct[1]) / var.mean()), 2)
    return float(np.median(list(ratios.values()))), {"players": int(len(h)), "gameweeks": int(g["gw"].max()), "ratios": ratios}


def source_gap(fp):
    """How far a change of source alone moves each percentile: 2024/25 Premier League players in both sources."""
    both = fp[(fp["season"] == "2024/25") & fp["pid"].notna() & fp["in_population"]]
    site = both[both["source"].str.startswith("Premier")].set_index("pid")
    ss = both[both["source"] == "SofaScore"].set_index("pid")
    ids = site.index.intersection(ss.index)
    diff = site.loc[ids, [f"pct_{k}" for k in KEYS]].to_numpy() - ss.loc[ids, [f"pct_{k}" for k in KEYS]].to_numpy()
    sd = pd.Series(np.sqrt(np.nanmean(diff ** 2, axis=0)), index=KEYS)
    pct = lambda x: x[[f"pct_{k}" for k in KEYS]].to_numpy()
    same = np.nanmean(np.abs(pct(site.loc[ids]) - pct(ss.loc[ids])))
    rng = np.random.default_rng(1)
    other = np.nanmean(np.abs(pct(site.loc[ids]) - pct(ss.loc[rng.permutation(ids)])))
    return sd, {"players": int(len(ids)), "same_player_gap": round(float(same), 1),
                "different_player_gap": round(float(other), 1)}


def history(cat, top5_url, rng, refit):
    site = from_pl_site(cat)
    ss = from_sofascore(cat, top5_url)
    d = pd.concat([site, ss], ignore_index=True)
    fp = fingerprints(d, {s: POP_MINUTES for s in d["season"].unique()}, rng)
    sd, check = source_gap(fp)
    if refit:
        fit_archetypes(fp[~((fp["season"] == "2024/25") & fp["source"].str.startswith("Premier"))]).to_csv(
            LIVE / "style_archetypes.csv", index_label="cluster")
    # 2024/25 is in both sources: keep SofaScore, which also has the players who were abroad
    fp = fp[~((fp["season"] == "2024/25") & fp["source"].str.startswith("Premier"))]
    # Keep only what the weekly run needs: this season's players, and percentiles rather than the source's own
    # numbers (SofaScore's per-90 figures are not ours to republish; percentiles are derived)
    fp = fp[fp["pid"].notna()].copy()
    fp.loc[fp["source"] == "SofaScore", [f"p90_{k}" for k in KEYS]] = np.nan
    keep = (["pid", "name", "season", "league", "team", "source", "minutes", "in_population", "population"]
            + [f"{p}_{k}" for p in ("pct", "sd", "p90") for k in KEYS])
    return fp[keep], sd, check


def fit_archetypes(fp):
    """k-means on every Premier League fingerprint since 2020/21, one cluster per name in ARCHETYPES."""
    pop = fp[fp["in_population"]]
    x = pop[[f"pct_{d}" for d in KEYS]].to_numpy() / 100
    km = KMeans(len(ARCHETYPES), n_init=50, random_state=0).fit(x)
    c = pd.DataFrame(km.cluster_centers_ * 100, columns=KEYS).round(1)
    c["players"] = np.bincount(km.labels_, minlength=len(c))
    names = list(ARCHETYPES)
    fit = np.array([[sum(sign * (row[k] - 50) for k, sign in ARCHETYPES[n].items()) / len(ARCHETYPES[n])
                     for n in names] for _, row in c.iterrows()])
    rows, cols = linear_sum_assignment(-fit)
    c.loc[rows, "name"] = [names[j] for j in cols]
    c.loc[rows, "fit"] = fit[rows, cols].round(1)            # how well the name describes the centre
    return c


def assign(fp, centres):
    """Nearest style centre, and the second nearest when it is almost as close (the player sits between two)."""
    x = fp[[f"pct_{d}" for d in KEYS]].to_numpy()
    dist = np.nanmean((x[:, None, :] - centres[KEYS].to_numpy()[None]) ** 2, axis=2)     # as k-means measures it
    order = dist.argsort(1)
    names = centres["name"].to_numpy()
    first, second = dist[np.arange(len(x)), order[:, 0]], dist[np.arange(len(x)), order[:, 1]]
    return names[order[:, 0]], np.where(second <= 1.3 * first, names[order[:, 1]], "")


def drift(fp, src_sd, inflate):
    """Change between each player's consecutive shown seasons, and how much of it chance can explain."""
    rows = []
    shown = fp[fp["pid"].notna() & (fp["minutes"] >= SHOW_MINUTES)].sort_values("season")
    for pid, g in shown.groupby("pid"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            a, b = g.loc[i - 1], g.loc[i]
            delta = np.array([b[f"pct_{k}"] - a[f"pct_{k}"] for k in KEYS])
            cross = a["source"] != b["source"]
            luck = np.array([a[f"sd_{k}"] ** 2 + b[f"sd_{k}"] ** 2 for k in KEYS]) * inflate
            s = np.sqrt(luck + cross * src_sd.to_numpy() ** 2)
            gap = np.nanmean(np.abs(delta))
            chance = np.nanmean(s) * np.sqrt(2 / np.pi)
            real = np.abs(delta) > 1.96 * s
            row = {"pid": int(pid), "from": a["season"], "to": b["season"], "gap": gap, "chance": chance,
                   "real_change": max(gap - chance, 0), "real_dims": int(real.sum()),
                   "new_club": not {club(t) for t in str(a["team"]).split(" / ")} & {club(t) for t in str(b["team"]).split(" / ")},
                   "new_source": bool(cross)}
            row.update({f"d_{k}": v for k, v in zip(KEYS, delta)})
            row.update({f"real_{k}": bool(v) for k, v in zip(KEYS, real)})
            row.update({f"band_{k}": v for k, v in zip(KEYS, 1.96 * s)})        # chance alone stays inside this
            rows.append(row)
    return pd.DataFrame(rows)


def self_match(fp):
    """Validation: is a player's closest fingerprint next season his own? Players with 900+ minutes in both."""
    pop = fp[fp["in_population"] & fp["pid"].notna()]
    seasons = sorted(pop["season"].unique())
    hits, n, size = [], 0, []
    for s0, s1 in zip(seasons, seasons[1:]):
        a, b = pop[pop["season"] == s0].set_index("pid"), pop[pop["season"] == s1].set_index("pid")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        cols = [f"pct_{k}" for k in KEYS]
        xb = b[cols].to_numpy()
        for pid in common:
            dist = np.nanmean(np.abs(xb - a.loc[pid, cols].to_numpy(float)), axis=1)
            rank = int((dist < dist[b.index.get_loc(pid)]).sum()) + 1
            hits.append(rank)
            size.append(len(b))
    hits = np.array(hits)
    return {"pairs": int(len(hits)), "top1_pct": round(float((hits == 1).mean() * 100), 1),
            "top5_pct": round(float((hits <= 5).mean() * 100), 1),
            "chance_top1_pct": round(float(np.mean(1 / np.array(size)) * 100), 2),
            "median_rank": float(np.median(hits))}


def main():
    warnings.filterwarnings("ignore", "Degrees of freedom", RuntimeWarning)       # pass accuracy with no passes
    ap = argparse.ArgumentParser()
    ap.add_argument("--pl", default=PL_URL)
    ap.add_argument("--top5", default=TOP5_URL)
    ap.add_argument("--history", action="store_true", help="rebuild 2020/21-2025/26 (downloads SofaScore data)")
    ap.add_argument("--clusters", action="store_true", help="with --history: refit the style clusters")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cat = read(a.pl, "players.csv")
    cat = cat[cat["status"] != "u"]

    if a.history:
        past, src_sd, check = history(cat, a.top5, rng, a.clusters)
        past.to_csv(LIVE / "style_history.csv", index=False)
        src_sd.rename("sd").to_csv(LIVE / "style_source_gap.csv", index_label="dim")
        (LIVE / "style_source_check.json").write_text(json.dumps(check, indent=2))
    past = pd.read_csv(LIVE / "style_history.csv")
    src_sd = pd.read_csv(LIVE / "style_source_gap.csv", index_col="dim")["sd"].reindex(KEYS)

    played = cat["opta_mins_played"].fillna(0)
    share = min(1.0, played.max() / (38 * 90))           # how far into the season we are
    now = fingerprints(from_opta(cat), {SEASON: POP_MINUTES * share}, rng)
    fp = pd.concat([past, now], ignore_index=True)
    centres = pd.read_csv(LIVE / "style_archetypes.csv")
    fp["archetype"], fp["also_close"] = assign(fp, centres)

    current = set(cat["player_id"])
    out = fp[fp["pid"].isin(current) & (fp["minutes"] >= SHOW_MINUTES)].copy()
    out["pid"] = out["pid"].astype(int)
    names = pd.read_csv(APP / "live_players.csv").set_index("player_id")["name"]
    out["name"] = out["pid"].map(names).fillna(out["name"])                  # the app's spelling for every season
    keep = (["pid", "name", "season", "league", "team", "source", "minutes", "archetype", "also_close"]
            + [f"{p}_{k}" for p in ("pct", "sd", "p90") for k in KEYS])
    out[keep].round(2).sort_values(["pid", "season"]).to_csv(APP / "style_profiles.csv", index=False)
    inflate, cal = calibrate(a.pl, rng)
    dr = drift(fp[fp["pid"].isin(current)], src_sd, inflate)
    dr.round(2).to_csv(APP / "style_drift.csv", index=False)

    full = dr[dr["from"].isin(past["season"]) & dr["to"].isin(past["season"])]
    metrics = {
        "dims": [{"key": k, "label": label, "group": group} for k, label, group, _ in DIMS],
        "archetypes": centres[["name"] + KEYS].round(1).to_dict("records"), "seasons": sorted(fp["season"].unique()), "players_shown": int(out["pid"].nunique()),
        "players_with_two_seasons": int(dr["pid"].nunique()),
        "self_match": self_match(fp),
        "real_dims_needed": REAL_DIMS,
        "noise_check": {**cal, "inflation_used": round(inflate, 2)},
        "share_real_stayed": round(float((full.loc[~full["new_club"], "real_dims"] >= REAL_DIMS).mean() * 100), 1),
        "share_real_moved": round(float((full.loc[full["new_club"], "real_dims"] >= REAL_DIMS).mean() * 100), 1),
        "source_check": json.loads((LIVE / "style_source_check.json").read_text()),
        "typical_change": round(float(full["gap"].median()), 1),
        "typical_chance": round(float(full["chance"].median()), 1),
        "real_change_stayed": round(float(full.loc[~full["new_club"], "real_change"].mean()), 2),
        "real_change_moved": round(float(full.loc[full["new_club"], "real_change"].mean()), 2),
        "pairs_stayed": int((~full["new_club"]).sum()), "pairs_moved": int(full["new_club"].sum()),
        "current_population": int(now["in_population"].sum()), "current_min_minutes": round(POP_MINUTES * share),
    }
    (APP / "style_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
