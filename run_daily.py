"""Daily job (GitHub Actions runs this every morning; nothing to do by hand):
  1. top up game history through yesterday (box scores + closing lines)
  2. grade yesterday's picks in the results tracker
  3. refit opponent-adjusted ratings as of today
  4. pull today's slate + lines (first lines seen are frozen for the day)
  5. simulate every game, score ML / spread / total 0-10
  6. write dashboard (docs/index.html), CSVs, and the Google Sheet tabs
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from nbamodel import store, tracker, outputs
from nbamodel.config import Config, season_of
from nbamodel.project import project_slate
from nbamodel.ratings import add_derived, fit

PICK_COLS = ["date", "away", "home", "proj_away", "proj_home", "proj_total", "proj_spread_home", "winner", "win_prob",
             "ml_pick", "ml_odds", "ml_prob", "ml_score", "spread_pick", "spread_edge", "spread_score",
             "total_pick", "total_edge", "total_score", "mkt_spread_home", "mkt_total", "proj_pace", "game_id"]


def add_rest_to_slate(slate: pd.DataFrame, games: pd.DataFrame, d: date) -> pd.DataFrame:
    last = pd.concat([games[["date", "home"]].rename(columns={"home": "t"}),
                      games[["date", "away"]].rename(columns={"away": "t"})]).groupby("t")["date"].max()
    y = d - timedelta(days=1)
    slate = slate.copy()
    slate["home_b2b"] = slate["home"].map(lambda t: float(last.get(t) == y))
    slate["away_b2b"] = slate["away"].map(lambda t: float(last.get(t) == y))
    return slate


def daily(today: date, games: pd.DataFrame, slate: pd.DataFrame, cfg: Config, push=True):
    gd = add_derived(games)
    log = tracker.grade(games)
    r = fit(gd, today, cfg)
    print(f"ratings as of {today}: {r.n_games} games this season, home edge {2 * r.home:.1f} pts/100, "
          f"B2B {r.b2b_off:+.1f} off / {r.b2b_def:+.1f} def")

    picks = pd.DataFrame()
    if len(slate):
        slate = tracker.freeze_lines(slate, today)
        slate = add_rest_to_slate(slate, games, today)
        picks = project_slate(r, slate, cfg)
        log = tracker.log_picks(picks, today)
        log = tracker.grade(games)
    log = log if isinstance(log, pd.DataFrame) else pd.DataFrame()
    record = tracker.record_by_score(log) if len(log) else pd.DataFrame()
    ratings = r.table()

    show = picks[[c for c in PICK_COLS if c in picks]] if len(picks) else picks
    outputs.write_dashboard(today, show, ratings, record, log)
    if len(show):
        print(show.drop(columns=["game_id"], errors="ignore").to_string(index=False))
    if push:
        res_cols = [c for c in ["date", "away", "home", "proj_away", "proj_home", "act_away", "act_home", "winner",
                                "act_winner", "ml_pick", "ml_score", "ml_hit", "spread_pick", "spread_score",
                                "spread_hit", "total_pick", "total_score", "total_hit", "err_spread", "err_total"] if c in log]
        outputs.push_to_sheet({
            "PY_Picks": show,
            "PY_Results": log[res_cols].sort_values("date", ascending=False) if len(log) else pd.DataFrame(),
            "PY_Record": record, "PY_Ratings": ratings,
        })
    return picks, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD (default: today, New York time)")
    ap.add_argument("--no-sheet", action="store_true")
    a = ap.parse_args()
    cfg = Config().load_calibration()
    today = date.fromisoformat(a.date) if a.date else datetime.now(ZoneInfo(cfg.timezone)).date()

    games = store.load_games()
    if len(games):
        start = max(games["date"].max() - timedelta(days=3), today - timedelta(days=30))
    else:  # first ever run: build last season + this season so far
        print("no history yet -> building (one-time, ~20-40 min)")
        store.build_all([season_of(today) - 1, season_of(today)], today - timedelta(days=1))
        start = today - timedelta(days=3)
    games = store.update_history(start, today - timedelta(days=1))
    slate = store.slate(today)
    if len(slate):
        slate = slate[slate["state"] == "pre"] if (slate["state"] == "pre").any() else slate
    daily(today, games, slate, cfg, push=not a.no_sheet)


if __name__ == "__main__":
    main()
