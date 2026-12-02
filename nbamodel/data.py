"""Turn raw parquet files into three clean tables: games, players (one row per player-game), lines."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from .config import ARENAS, CITIES, RAW, TEAMS

BOX = {"field_goals_made": "fgm", "field_goals_attempted": "fga", "three_point_field_goals_made": "fg3m",
       "three_point_field_goals_attempted": "fg3a", "free_throws_made": "ftm", "free_throws_attempted": "fta",
       "offensive_rebounds": "orb", "defensive_rebounds": "drb", "assists": "ast", "steals": "stl",
       "blocks": "blk", "total_turnovers": "tov", "fouls": "pf"}


def _read(name: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / name / "*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_games() -> pd.DataFrame:
    s = _read("schedules")
    s = s[s["home_abbreviation"].isin(TEAMS) & s["away_abbreviation"].isin(TEAMS)]
    s = s[s["season_type"].isin([2, 3, 5])].copy()
    tip = pd.to_datetime(s["date"], utc=True).dt.tz_convert("America/New_York")
    g = pd.DataFrame({
        "game_id": s["game_id"].astype("int64"), "season": s["season"].astype(int),
        "stype": s["season_type"].astype(int), "tip": tip, "date": tip.dt.tz_localize(None).dt.normalize(),
        "home": s["home_abbreviation"], "away": s["away_abbreviation"],
        "neutral": s["neutral_site"].fillna(False).astype(bool),
        "city": s["venue_address_city"].fillna(""),
        "completed": s["status_type_completed"].fillna(False).astype(bool),
        "home_pts": pd.to_numeric(s["home_score"], errors="coerce"),
        "away_pts": pd.to_numeric(s["away_score"], errors="coerce"),
        "periods": pd.to_numeric(s["status_period"], errors="coerce"),
    })
    # 2020 bubble restart: every game neutral in Orlando
    bubble = (g["season"] == 2020) & (g["date"] >= "2020-07-01")
    g.loc[bubble, "neutral"] = True
    g.loc[bubble, "city"] = "Orlando"
    g = g.drop_duplicates("game_id").sort_values(["tip", "game_id"]).reset_index(drop=True)

    tb = _read("team_box")
    tb = tb[tb["team_abbreviation"].isin(TEAMS)].copy()
    tb["game_id"] = tb["game_id"].astype("int64")
    tb["total_turnovers"] = pd.to_numeric(tb["total_turnovers"], errors="coerce").fillna(
        pd.to_numeric(tb["turnovers"], errors="coerce"))
    keep = tb[["game_id", "team_home_away"] + list(BOX)].rename(columns=BOX)
    for c in BOX.values():
        keep[c] = pd.to_numeric(keep[c], errors="coerce")
    for side in ("home", "away"):
        part = keep[keep["team_home_away"] == side].drop(columns="team_home_away").drop_duplicates("game_id")
        g = g.merge(part.add_prefix(f"{side}_").rename(columns={f"{side}_game_id": "game_id"}), on="game_id", how="left")

    done = g["completed"] & g["home_pts"].gt(0) & g["home_fga"].notna()
    g["completed"] = done
    g["periods"] = g["periods"].where(g["periods"] >= 4, 4)
    g["minutes"] = 48 + 5 * (g["periods"] - 4)
    for side in ("home", "away"):
        g[f"{side}_poss_est"] = g[f"{side}_fga"] - g[f"{side}_orb"] + g[f"{side}_tov"] + 0.44 * g[f"{side}_fta"]
    g["poss"] = 0.5 * (g["home_poss_est"] + g["away_poss_est"])
    g["pace"] = g["poss"] * 48 / g["minutes"]            # possessions per 48
    g["margin"] = g["home_pts"] - g["away_pts"]
    g["total"] = g["home_pts"] + g["away_pts"]
    g["loc_lat"], g["loc_lon"], g["alt"] = zip(*[_loc(r) for r in g[["home", "neutral", "city"]].itertuples(index=False)])
    return g


def _loc(r):
    home, neutral, city = r
    if neutral and city in CITIES:
        lat, lon = CITIES[city]
        return lat, lon, 0.0
    lat, lon, alt = ARENAS[home]
    return lat, lon, (0.0 if neutral else float(alt))


def load_players() -> pd.DataFrame:
    p = _read("player_box")
    p = p[p["team_abbreviation"].isin(TEAMS) & p["season_type"].isin([2, 3, 5])].copy()
    cols = {"game_id": "game_id", "team_abbreviation": "team", "athlete_id": "pid", "athlete_display_name": "name",
            "minutes": "min", "points": "pts", "field_goals_made": "fgm", "field_goals_attempted": "fga",
            "three_point_field_goals_made": "fg3m", "three_point_field_goals_attempted": "fg3a",
            "free_throws_made": "ftm", "free_throws_attempted": "fta", "offensive_rebounds": "orb",
            "defensive_rebounds": "drb", "assists": "ast", "steals": "stl", "blocks": "blk", "turnovers": "tov",
            "fouls": "pf", "plus_minus": "pm", "starter": "starter", "did_not_play": "dnp", "reason": "reason"}
    p = p[list(cols)].rename(columns=cols)
    p["game_id"] = p["game_id"].astype("int64")
    p["pid"] = pd.to_numeric(p["pid"], errors="coerce").astype("Int64")
    for c in ["min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "orb", "drb", "ast", "stl", "blk", "tov", "pf", "pm"]:
        p[c] = pd.to_numeric(p[c].astype(str).str.replace("+", "", regex=False), errors="coerce")
    p["min"] = p["min"].fillna(0.0)
    p = p.dropna(subset=["pid"]).drop_duplicates(["game_id", "pid"])
    return p.reset_index(drop=True)


def load_lines() -> pd.DataFrame:
    path = RAW / "lines" / "closing_lines_odds_api.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["game_id", "close_spread", "close_total"])
    c = pd.read_parquet(path)
    out = pd.DataFrame({"game_id": c["game_id"].astype("int64"),
                        "close_spread": pd.to_numeric(c["home_point"], errors="coerce"),   # home line, - = home fav
                        "close_total": pd.to_numeric(c["over_under"], errors="coerce"),
                        "n_books": c["n_books"]})
    return out.drop_duplicates("game_id")


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = load_games().merge(load_lines(), on="game_id", how="left")
    p = load_players()
    p = p[p["game_id"].isin(g["game_id"])]
    return g, p
