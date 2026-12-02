"""Run the daily pipeline for a past date with ESPN replaced by archived data (no internet to ESPN needed).

  python -m tests.test_daily_offline 2026-11-28
"""
import sys

import pandas as pd

import run_daily
from nbamodel import data, live
from nbamodel.config import DATA

day = sys.argv[1] if len(sys.argv) > 1 else "2026-11-28"
g = data.load_games()
games = g[g["date"] == pd.Timestamp(day)]
dk = pd.read_parquet(DATA / "raw" / "dk_lines.parquet")
sl = games[["game_id", "tip", "home", "away", "neutral"]].merge(dk, on="game_id", how="left")
sl["tip"] = sl["tip"].astype(str)
sl["state"] = "pre"
sl["home_team_id"] = sl["away_team_id"] = None
live.slate = lambda d: sl.copy()
live.injuries = lambda: pd.DataFrame(columns=["pid", "name", "team", "status", "detail", "out"])
live.roster = lambda tid: []
run_daily.LOG = DATA / "picks_log_test.csv"
if run_daily.LOG.exists():
    run_daily.LOG.unlink()
sys.argv = ["run_daily.py", "--date", day, "--no-fetch"]
run_daily.main()
log = pd.read_csv(run_daily.LOG)
print(log[["away", "home", "spread_pick", "spread_result", "total_pick", "total_result", "ml_pick", "ml_result"]])
run_daily.LOG.unlink()
