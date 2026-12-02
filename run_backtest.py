"""Full walk-forward backtest.

  python run_backtest.py              # fetch data, build features, backtest, write report
  python run_backtest.py --no-fetch   # reuse downloaded data

Seasons: 2023-24 and 2024-25 = backtest; 2025-26 and 2026-27 so far = holdout (never used for tuning).
Settings were tuned on 2021-22 and 2022-23 only. Player box-score prior is learned on games before July 2023.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import pandas as pd

from nbamodel import backtest as B
from nbamodel import data, dk_lines, fetch, report
from nbamodel.config import BACKTEST_SEASONS, DATA, FIRST_SEASON, HOLDOUT_SEASONS, OUT, Config
from nbamodel.features import build_features

BOX_UNTIL = "2023-07-01"
WARMUP_START = "2022-10-15"     # 2022-23 predictions only feed the error-SD estimates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    cfg = Config()
    cur = max(HOLDOUT_SEASONS)
    if not a.no_fetch:
        fetch.fetch(list(range(FIRST_SEASON - 1, cur + 1)), refresh_current=cur)
    g, p = data.build()
    g = g[g["season"] >= FIRST_SEASON]
    if not a.no_fetch:
        dk_lines.harvest(g.loc[g["completed"] & (g["season"] >= 2026), "game_id"])
    print("building point-in-time features ...")
    feats, _ = build_features(g, p, cfg, pd.Timestamp(BOX_UNTIL))
    m = g.merge(feats, on="game_id")
    print("walk-forward backtest ...")
    bt = B.add_sds(B.walk_forward(m, cfg, WARMUP_START))
    sigma = B.market_win_model(m, BOX_UNTIL)
    ev = B.evaluate(bt, cfg, sigma)
    dk_path = DATA / "raw" / "dk_lines.parquet"
    dk = pd.DataFrame()
    if dk_path.exists():
        # Opening lines are posted before injury news, so this run hides who actually played: lineups come only
        # from each team's recent games (what was knowable before the injury report).
        print("open-line test without injury hindsight ...")
        f2, _ = build_features(g, p, cfg, pd.Timestamp(BOX_UNTIL), verbose=False, known_lineups=False)
        bt2 = B.add_sds(B.walk_forward(g.merge(f2, on="game_id"), cfg, "2024-10-01", verbose=False), floor_games=300)
        dk = B.evaluate_dk(bt2, pd.read_parquet(dk_path))
        dk.to_csv(OUT / "backtest_draftkings_open.csv", index=False)

    OUT.mkdir(exist_ok=True)
    seasons = list(BACKTEST_SEASONS) + list(HOLDOUT_SEASONS)
    summ = [B.summarize(ev[ev["season"] == s], f"{s - 1}-{str(s)[2:]}") for s in seasons if (ev["season"] == s).any()]
    summ.append(B.summarize(ev[ev["season"].isin(BACKTEST_SEASONS)], "Backtest 2023-25 combined"))
    keep = ["game_id", "date", "season", "home", "away", "home_pts", "away_pts", "proj_home", "proj_away",
            "proj_margin", "proj_total", "sd_margin", "sd_total", "close_spread", "close_total", "p_home_win",
            "mkt_p_home", "spread_side", "spread_edge", "spread_profit", "total_side", "total_edge", "total_profit",
            "ml_side", "ml_edge", "ml_profit"]
    ev[keep].to_csv(OUT / "backtest_predictions.csv", index=False)
    last = ev.sort_values("date").iloc[-1]
    calib = {"sd_margin": float(last["sd_margin"]), "sd_total": float(last["sd_total"]),
             "sd_team": float(last["sd_team"]), "wp_a": float(last["wp_a"]), "wp_b": float(last["wp_b"]),
             "market_sigma": sigma, "updated": datetime.now().isoformat()}
    (DATA / "calibration.json").write_text(json.dumps(calib, indent=2))
    report.write_backtest(ev, dk, summ, seasons)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
