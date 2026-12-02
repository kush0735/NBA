"""Offline test of the line tracker: synthetic DraftKings Network HTML + three snapshots with a sharp move.

  python -m tests.test_market_offline
"""
import shutil
from datetime import datetime, timedelta

import pandas as pd

from nbamodel import market, report, splits
from nbamodel.config import DATA

HTML = """<html><body><div class='nav'>NFL NBA NHL</div>
<div class='game'><div class='title'><a>MEM Grizzlies @ PHI 76ers</a></div><div>Tue 12/1 · 7:10 PM ET</div>
<div>Selection</div><div>Odds</div><div>Handle</div><div>Bets</div>
<div>Moneyline</div>
<div><a>PHI 76ers</a></div><div><a>&minus;179</a></div><div>{ml_h}%</div><div>{ml_b}%</div>
<div><a>MEM Grizzlies</a></div><div><a>+150</a></div><div>{ml_h2}%</div><div>{ml_b2}%</div>
<div>Spread</div>
<div><a>PHI 76ers</a> <span>{line}</span></div><div><a>&minus;110</a></div><div>{sp_h}%</div><div>{sp_b}%</div>
<div><a>MEM Grizzlies</a> <span>{line2}</span></div><div><a>&minus;110</a></div><div>{sp_h2}%</div><div>{sp_b2}%</div>
<div>Total</div>
<div>Over {tot}</div><div>&minus;110</div><div>62%</div><div>67%</div>
<div>Under {tot}</div><div>&minus;110</div><div>38%</div><div>33%</div>
<div>Line movement</div><div>Splits movement</div></div></body></html>"""

saved = market.MDIR
tmp = DATA / "market_test"
shutil.rmtree(tmp, ignore_errors=True)
market.MDIR, market.SNAP, market.FLAGS = tmp, tmp / "snapshots", tmp / "flags_log.csv"

t0 = datetime(2026, 12, 1, 10, 0)
steps = [  # line (home), spread handle/bets home, time offset
    (-4.5, 60, 70, 0), (-4.5, 55, 62, 60), (-3.0, 40, 72, 100),   # 72% of bets on PHI but line drops toward MEM
]
for line, h, b, dt in steps:
    html = HTML.format(ml_h=70, ml_b=80, ml_h2=30, ml_b2=20, line=f"{line:+g}".replace("-", "&minus;"),
                       line2=f"{-line:+g}", sp_h=h, sp_b=b, sp_h2=100 - h, sp_b2=100 - b, tot="225.5")
    sp = splits.parse_dkn(html)
    slate = pd.DataFrame([{"game_id": 1, "tip": "2026-12-02T00:10Z", "home": "PHI", "away": "MEM", "state": "pre",
                           "spread_home": line, "total": 225.5, "ml_home": -179, "ml_away": 150,
                           "open_spread_home": -4.5, "open_total": 224.0}])
    snap = market.snapshot(slate, sp, t0 + timedelta(minutes=dt))
    market.save_snapshot(snap)
print(sp[["market", "side", "selection", "line", "odds", "handle", "bets"]])
hist = market.load_history(["2026-12-01"])
sc = pd.DataFrame([{"game_id": 1, "game_date": "2026-12-01", "tip": "2026-12-01 19:10", "away": "MEM", "home": "PHI", **r}
                   for r in market.score_game(hist, {"spread": "away"})])
print(sc[["market", "side", "score", "reasons", "handle", "bets"]].to_string())
log, new = market.update_flags(sc, t0 + timedelta(minutes=100))
print("new flags:", len(new))
g = market.grade_flags(pd.DataFrame([{"game_id": 1, "home_pts": 110, "away_pts": 108}]))
print(g[["market", "side", "line_now", "result", "profit", "clv"]])
report.write_market(t0, pd.DataFrame([{"game_id": 1}]), hist, sc, g, "draftkings-network")
shutil.rmtree(tmp, ignore_errors=True)
