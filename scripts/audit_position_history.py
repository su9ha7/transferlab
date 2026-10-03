"""
Position audit: compare the snapshot position used in the ML dataset with a
season-specific position derived from historical Transfermarkt lineups.

READ-ONLY with respect to the ML pipeline. It writes only:
    reports/position_audit_player_seasons.csv
    reports/position_audit_summary.txt

Proposed mapping (one position group per player-season):
  1. Take every lineup row for the player in Premier League (GB1) games of
     that season where the player STARTED.
  2. Map each detailed lineup position to a group using Transfermarkt's own
     players.sub_position -> players.position taxonomy
     (e.g. Right Winger -> Attack, Defensive Midfield -> Midfield).
  3. Season position = the group with the most starts (mode).
     Policy "wide_neutral" (default, recommended): "Left Midfield" and
     "Right Midfield" slots are formation-ambiguous (wing-backs in a back
     three and wide midfielders in a 4-4-2 share them), so they do not vote.
     If a player-season's only starts are in those slots, the lineups cannot
     decide, so the snapshot position is kept (source
     "wide_only_keep_snapshot").
     Policy "tm_taxonomy": every slot votes using the taxonomy as-is.
  4. Fallbacks, in order, when step 3 has no data or a tie:
       a. starts in ALL competitions that season
       b. bench listings (substitutes) in GB1 that season
       c. snapshot position (flagged as "snapshot_fallback")
  Ties at any level are broken by the next level; if still tied, by the
  snapshot position if it is among the tied groups, else alphabetically
  (flagged "tie").

Season convention matches the dataset: games.season '2023' = 2023-24.
"""
import argparse
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "raw" / "transfermarket" / "transfermarkt-datasets.duckdb"
DATA_PATH = ROOT / "data" / "processed" / "market_acceleration_features_2020_2024.csv"
PLAYER_INFO_PATH = ROOT / "data" / "processed" / "player_info.csv"
WIDE_SLOTS = {"Left Midfield", "Right Midfield"}

# Coarse labels that occasionally appear directly in game_lineups
DIRECT_GROUPS = {"attack": "Attack", "midfield": "Midfield",
                 "defender": "Defender", "goalkeeper": "Goalkeeper"}


def load_lineup_counts(con: duckdb.DuckDBPyConnection, player_ids, seasons) -> pd.DataFrame:
    """Counts of lineup rows per player, season, scope (gb1/all), type and detailed position."""
    con.register("ids", pd.DataFrame({"player_id": list(player_ids)}))
    season_list = ",".join(f"'{s}'" for s in seasons)
    return con.sql(f"""
        SELECT gl.player_id,
               CAST(g.season AS INTEGER)          AS season,
               g.competition_id = 'GB1'           AS is_gb1,
               gl.type,
               gl.position,
               COUNT(*)                           AS n
        FROM game_lineups gl
        JOIN games g ON gl.game_id = g.game_id
        JOIN ids     ON gl.player_id = ids.player_id
        WHERE g.season IN ({season_list})
        GROUP BY ALL
    """).df()


def position_group_map(con) -> dict:
    pairs = con.sql("""SELECT DISTINCT sub_position, position FROM players
                       WHERE sub_position IS NOT NULL AND position <> 'Missing'""").fetchall()
    mapping = {sub: grp for sub, grp in pairs}
    mapping["Sweeper"] = "Defender"
    return mapping


def to_group(pos, mapping):
    if pos is None or str(pos).strip() == "":
        return None
    if pos in mapping:
        return mapping[pos]
    return DIRECT_GROUPS.get(str(pos).strip().lower())


def pick(counts: pd.Series, snapshot: str):
    """Return (group, is_tie) from a Series group->count, or (None, False)."""
    counts = counts[counts > 0]
    if counts.empty:
        return None, False
    top = counts[counts == counts.max()].index.tolist()
    if len(top) == 1:
        return top[0], False
    return top, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["wide_neutral", "tm_taxonomy"], default="wide_neutral")
    policy = ap.parse_args().policy
    out_rows = ROOT / "reports" / f"position_audit_player_seasons_{policy}.csv"
    out_summary = ROOT / "reports" / f"position_audit_summary_{policy}.txt"

    df = pd.read_csv(DATA_PATH)
    pi = pd.read_csv(PLAYER_INFO_PATH, usecols=["player_name", "player_id"])
    df = df.merge(pi, on="player_name", how="left", validate="many_to_one")
    assert df["player_id"].notna().all(), "every row must map to a Transfermarkt player_id"

    con = duckdb.connect(str(DB_PATH), read_only=True)
    mapping = position_group_map(con)
    lc = load_lineup_counts(con, df["player_id"].unique(), sorted(df["season"].unique()))
    con.close()

    lc["group"] = lc["position"].map(lambda p: to_group(p, mapping))
    unmapped = lc[lc["group"].isna()]["position"].unique().tolist()
    lc = lc.dropna(subset=["group"])

    levels = {
        "gb1_starts": lc[lc.is_gb1 & (lc.type == "starting_lineup")],
        "all_comp_starts": lc[lc.type == "starting_lineup"],
        "gb1_bench": lc[lc.is_gb1 & (lc.type == "substitutes")],
    }
    # display only: all GB1 starts by detailed slot, including wide slots
    gb1_slots = (lc[lc.is_gb1 & (lc.type == "starting_lineup")]
                 .groupby(["player_id", "season", "position"])["n"].sum())
    if policy == "wide_neutral":
        # wide slots vote only as a last resort, as Midfield
        wide = lc[lc.position.isin(WIDE_SLOTS) & (lc.type == "starting_lineup")]
        nw = {k: v[~v.position.isin(WIDE_SLOTS)] for k, v in levels.items()}
        # order: non-wide starts (GB1, all comps) -> wide-only -> GB1 bench
        levels = {"gb1_starts": nw["gb1_starts"], "all_comp_starts": nw["all_comp_starts"],
                  "wide_slots_only": wide, "gb1_bench": nw["gb1_bench"]}
    tables = {k: v.groupby(["player_id", "season", "group"])["n"].sum().unstack(fill_value=0)
              for k, v in levels.items()}

    rows = []
    for r in df[["player_name", "player_id", "season", "position", "minutes_played"]].itertuples(index=False):
        key = (r.player_id, r.season)
        chosen, source, tie, candidates = None, None, False, None
        for level, t in tables.items():
            if key not in t.index:
                continue
            grp, is_tie = pick(t.loc[key], r.position)
            if grp is None:
                continue
            if level == "wide_slots_only":
                # only Left/Right Midfield starts: wing-back vs wide midfielder
                # cannot be told apart from lineups, so keep the snapshot
                chosen, source = r.position, "wide_only_keep_snapshot"
                break
            if not is_tie:
                chosen, source = grp, level
                break
            candidates = candidates or grp          # remember the first tie, try next level
        if chosen is None and candidates:
            tie = True
            chosen = r.position if r.position in candidates else sorted(candidates)[0]
            source = "tie"
        if chosen is None:
            chosen, source = r.position, "snapshot_fallback"

        gb1 = tables["gb1_starts"].loc[key] if key in tables["gb1_starts"].index else pd.Series(dtype=int)
        total = int(gb1.sum())
        slots = gb1_slots.loc[key] if key in gb1_slots.index else pd.Series(dtype=int)
        rows.append({
            "player_name": r.player_name, "player_id": int(r.player_id), "season": int(r.season),
            "minutes_played": r.minutes_played,
            "snapshot_position": r.position, "season_position": chosen, "source": source,
            "changed": chosen != r.position,
            "gb1_starts_voting": total,
            "share_of_voting_starts": round(gb1.get(chosen, 0) / total, 3) if total else None,
            "gb1_starts_by_slot": "; ".join(f"{g}:{int(n)}" for g, n in slots.sort_values(ascending=False).items()),
        })

    out = pd.DataFrame(rows)
    out_rows.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_rows, index=False)

    n = len(out)
    lines = [
        f"POSITION AUDIT (snapshot vs season-specific lineup position) - policy: {policy}",
        "=" * 64,
        f"Player-seasons: {n}",
        f"Changed position vs snapshot: {int(out.changed.sum())} ({out.changed.mean():.1%})",
        f"Players with >=1 changed season: {out[out.changed].player_id.nunique()} of {out.player_id.nunique()}",
        f"No historical lineup position (snapshot fallback): {int((out.source == 'snapshot_fallback').sum())}",
        f"Unresolved ties (snapshot kept / alphabetical): {int((out.source == 'tie').sum())}",
        f"Unmapped lineup position labels (ignored): {unmapped}",
        "",
        "Source of season position:",
        out.source.value_counts().to_string(),
        "",
        "Changed by season:",
        out.groupby("season").changed.agg(["sum", "count"]).to_string(),
        "",
        "Transitions (snapshot -> season):",
        out[out.changed].groupby(["snapshot_position", "season_position"]).size()
           .sort_values(ascending=False).to_string(),
        "",
        "Changed rows by minutes played:",
        out[out.changed].assign(band=pd.cut(out.minutes_played, [-1, 449, 900, 1e9],
                                            labels=["<450", "450-900", "900+"]))
           .band.value_counts().sort_index().to_string(),
    ]
    out_summary.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
