"""Line-movement + betting-splits tracker (GitHub Actions runs it every 15 minutes, 9 AM - midnight New York).

  python run_market.py

Each run: snapshot DraftKings lines (ESPN) and % handle / % bets (DraftKings Network) for today's and tomorrow's
games, score every side for sharp-money signals, log new flags, grade finished flags, write docs/market.html.
Optional alerts: set the repository variable SHARP_ALERTS=on to get a GitHub notification (an issue comment) for
every strong flag.
"""
from __future__ import annotations

import json
import os
from datetime import timedelta

import pandas as pd
import requests

from nbamodel import live, market, report, splits


def alert(new: pd.DataFrame) -> None:
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if os.environ.get("SHARP_ALERTS", "").lower() != "on" or not token or not repo or not len(new):
        return
    strong = new[new["score"] >= market.STRONG_SCORE]
    if not len(strong):
        return
    api = f"https://api.github.com/repos/{repo}"
    hd = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    issues = requests.get(f"{api}/issues", headers=hd, params={"state": "open", "labels": "sharp-alerts"}, timeout=30).json()
    if issues and isinstance(issues, list):
        num = issues[0]["number"]
    else:
        num = requests.post(f"{api}/issues", headers=hd, timeout=30, json={
            "title": "Sharp money alerts", "labels": ["sharp-alerts"],
            "body": "The line tracker comments here when it flags a strong sharp-money signal."}).json()["number"]
    lines = [f"**{r.away} @ {r.home}** — {r.market.upper()} {r.side} (score {r.score:.0f})  \n{r.reasons}"
             for r in strong.itertuples()]
    requests.post(f"{api}/issues/{num}/comments", headers=hd, json={"body": "\n\n".join(lines)}, timeout=30)


def main():
    ts = market.now_et()
    days = [ts.date() - timedelta(days=1), ts.date(), ts.date() + timedelta(days=1)]
    slates = [s for s in (live.slate(d) for d in days) if len(s)]
    allg = pd.concat(slates, ignore_index=True).drop_duplicates("game_id") if slates else pd.DataFrame()
    upcoming = allg[allg["state"] == "pre"] if len(allg) else allg

    sp, src = splits.fetch_splits() if len(upcoming) else (pd.DataFrame(), "skipped")
    print(f"{ts:%Y-%m-%d %H:%M} games pre-tip: {len(upcoming)}, splits source: {src}, split rows: {len(sp)}")
    if len(upcoming):
        snap = market.snapshot(upcoming, sp, ts)
        market.save_snapshot(snap)

    dates = sorted({str(d) for d in days})
    hist = market.load_history(dates)
    scores = pd.DataFrame()
    new = pd.DataFrame()
    if len(hist) and len(upcoming):
        msides = market.model_sides_today()
        rows = []
        for gid, h in hist[hist["game_id"].isin(upcoming["game_id"])].groupby("game_id"):
            for r in market.score_game(h, msides.get(int(gid))):
                rows.append({"game_id": gid, "game_date": h["game_date"].iloc[0], "tip": h["tip"].iloc[0],
                             "away": h["away"].iloc[0], "home": h["home"].iloc[0], **r})
        scores = pd.DataFrame(rows)
        if len(scores):
            _, new = market.update_flags(scores, ts)
            alert(new)
    done = allg[allg["state"] == "post"] if len(allg) else allg
    flags = market.grade_flags(done) if len(done) else (pd.read_csv(market.FLAGS) if market.FLAGS.exists() else pd.DataFrame())
    report.write_market(ts, upcoming, hist, scores, flags, src)
    (market.MDIR / "last_run.json").write_text(json.dumps(
        {"ts": str(ts), "games": int(len(upcoming)), "splits_source": src, "split_rows": int(len(sp)),
         "new_flags": int(len(new))}, indent=1))


if __name__ == "__main__":
    main()
