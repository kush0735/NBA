"""Build history (if needed), walk-forward backtest, calibrate, save data/calibration.json.

  python run_backtest.py               # backtest last season + this season so far
  python run_backtest.py --tune        # also grid-search half-life / shrinkage / prior weight
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from nbamodel import backtest, store
from nbamodel.config import Config, season_of
from nbamodel.ratings import add_derived


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--start", help="first date to test (default: start of last season + 3 weeks)")
    a = ap.parse_args()
    cfg = Config()
    today = datetime.now(ZoneInfo(cfg.timezone)).date()
    cur = season_of(today)
    games = store.build_all([cur - 2, cur - 1, cur], today - timedelta(days=1))
    g = add_derived(games)
    start = date.fromisoformat(a.start) if a.start else store.season_window(cur - 1)[0] + timedelta(days=21)
    rep = backtest.run(g, cfg, start, today - timedelta(days=1), do_tune=a.tune)
    print(json.dumps({k: rep[k] for k in ("params", "accuracy")}, indent=2))
    print(pd.DataFrame(rep["out_of_sample_buckets"]).to_string(index=False))


if __name__ == "__main__":
    main()
