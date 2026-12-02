"""Daily job (GitHub Actions runs it twice a day; nothing to do by hand).

  1. refresh this season's box scores; harvest DraftKings closing lines for finished games
  2. today's slate, DraftKings lines, rosters and injury report from ESPN
  3. rebuild point-in-time features, retrain on every finished game, project today's games
  4. price ML / spread / total / team totals against the lines, flag edges
  5. log picks (lines frozen at first sight), grade finished picks incl. closing-line value
  6. write docs/index.html (phone dashboard) and output/picks_today.csv

  python run_daily.py                 # today (New York time)
  python run_daily.py --date 2026-12-05 --no-fetch
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nbamodel import data, dk_lines, fetch, live, report
from nbamodel.config import ARENAS, DATA, FIRST_SEASON, OUT, TIMEZONE, Config
from nbamodel.features import build_features
from nbamodel.model import (ScoreModel, american_payout, american_to_prob, game_projection, p_over, side_frame)

LOG = DATA / "picks_log.csv"
DEFAULT_CAL = {"sd_margin": 12.8, "sd_total": 19.0, "sd_team": 11.5, "wp_a": 0.0, "wp_b": 0.127}


def season_of(d):
    return d.year + 1 if d.month >= 8 else d.year


def add_slate_games(g: pd.DataFrame, sl: pd.DataFrame, today) -> pd.DataFrame:
    new = sl[~sl["game_id"].isin(g["game_id"])]
    if not len(new):
        return g
    tip = pd.to_datetime(new["tip"], utc=True).dt.tz_convert(TIMEZONE)
    rows = pd.DataFrame({"game_id": new["game_id"].astype("int64"), "season": season_of(today), "stype": 2,
                         "tip": tip, "date": pd.Timestamp(today), "home": new["home"], "away": new["away"],
                         "neutral": new["neutral"].astype(bool), "city": "", "completed": False})
    rows["loc_lat"] = rows["home"].map(lambda t: ARENAS[t][0])
    rows["loc_lon"] = rows["home"].map(lambda t: ARENAS[t][1])
    rows["alt"] = rows.apply(lambda r: 0.0 if r["neutral"] else float(ARENAS[r["home"]][2]), axis=1)
    return pd.concat([g, rows], ignore_index=True)


def latest_team(p: pd.DataFrame, g: pd.DataFrame) -> dict:
    x = p[p["min"] > 0].merge(g[["game_id", "date"]], on="game_id").sort_values("date")
    last = x.groupby("pid").tail(1)
    return {int(r.pid): (r.team, r.date) for r in last.itertuples()}


def price_games(proj: pd.DataFrame, sl: pd.DataFrame, cal: dict, cfg: Config) -> pd.DataFrame:
    x = proj.merge(sl, on="game_id", how="left", suffixes=("", "_sl"))
    x["p_home_win"] = 1 / (1 + np.exp(-(cal["wp_a"] + cal["wp_b"] * x["proj_margin"])))
    sdm, sdt = cal["sd_margin"], cal["sd_total"]
    out = []
    for r in x.itertuples(index=False):
        d = r._asdict()
        # spread
        d["spread_pick"], d["spread_edge"], d["spread_price"] = "", np.nan, np.nan
        if pd.notna(getattr(r, "spread_home", np.nan)):
            hw, hp = p_over(r.proj_margin, sdm, -r.spread_home)
            ph = float(hw / (hw + (1 - hw - hp)))
            hpr = r.spread_home_price if pd.notna(r.spread_home_price) else -110
            apr = r.spread_away_price if pd.notna(r.spread_away_price) else -110
            eh, ea = ph - float(american_to_prob(hpr)), (1 - ph) - float(american_to_prob(apr))
            if eh >= ea:
                d.update(spread_pick=f"{r.home} {r.spread_home:+g}", spread_edge=eh, spread_price=hpr, spread_p=ph)
            else:
                d.update(spread_pick=f"{r.away} {-r.spread_home:+g}", spread_edge=ea, spread_price=apr, spread_p=1 - ph)
        # total
        d["total_pick"], d["total_edge"], d["total_price"], d["total_line"] = "", np.nan, np.nan, getattr(r, "total", np.nan)
        if pd.notna(d["total_line"]):
            ow, op = p_over(r.proj_total, sdt, d["total_line"])
            po = float(ow / (ow + (1 - ow - op)))
            opr = r.over_price if pd.notna(r.over_price) else -110
            upr = r.under_price if pd.notna(r.under_price) else -110
            eo, eu = po - float(american_to_prob(opr)), (1 - po) - float(american_to_prob(upr))
            if eo >= eu:
                d.update(total_pick=f"Over {d['total_line']:g}", total_edge=eo, total_price=opr, total_p=po)
            else:
                d.update(total_pick=f"Under {d['total_line']:g}", total_edge=eu, total_price=upr, total_p=1 - po)
        # moneyline
        d["ml_pick"], d["ml_edge"], d["ml_price"] = "", np.nan, np.nan
        if pd.notna(getattr(r, "ml_home", np.nan)) and pd.notna(getattr(r, "ml_away", np.nan)):
            ph = float(d["p_home_win"])
            evh = ph * float(american_payout(r.ml_home)) - (1 - ph)
            eva = (1 - ph) * float(american_payout(r.ml_away)) - ph
            if evh >= eva:
                d.update(ml_pick=f"{r.home} {r.ml_home:+.0f}", ml_edge=ph - float(american_to_prob(r.ml_home)), ml_price=r.ml_home)
            else:
                d.update(ml_pick=f"{r.away} {r.ml_away:+.0f}", ml_edge=(1 - ph) - float(american_to_prob(r.ml_away)), ml_price=r.ml_away)
        out.append(d)
    x = pd.DataFrame(out)
    x["spread_flag"] = x["spread_edge"] >= cfg.min_edge_spread
    x["total_flag"] = x["total_edge"] >= cfg.min_edge_total
    x["ml_flag"] = x["ml_edge"] >= cfg.min_edge_ml
    return x


def grade(log: pd.DataFrame, g: pd.DataFrame, dk: pd.DataFrame) -> pd.DataFrame:
    if not len(log):
        return log
    res = g[g["completed"]][["game_id", "home_pts", "away_pts"]]
    log = log.drop(columns=[c for c in ("home_pts", "away_pts") if c in log]).merge(res, on="game_id", how="left")
    if len(dk):
        ok = dk["found"].astype(bool) if "found" in dk else pd.Series(True, index=dk.index)
        closes = dk[ok][["game_id", "spread_home", "total"]].rename(
            columns={"spread_home": "close_spread_home", "total": "close_total"})
    else:
        closes = pd.DataFrame(columns=["game_id", "close_spread_home", "close_total"])
    log = log.drop(columns=[c for c in ("close_spread_home", "close_total") if c in log]).merge(closes, on="game_id", how="left")
    done = log["home_pts"].notna()
    m = log["home_pts"] - log["away_pts"]
    t = log["home_pts"] + log["away_pts"]
    home_side = pd.Series([str(a).startswith(str(b)) for a, b in zip(log["spread_pick"].fillna(""), log["home"])], index=log.index)
    sres = np.where(home_side, m + log["spread_home"], -(m + log["spread_home"]))
    log["spread_result"] = np.where(done, np.sign(sres), np.nan)
    over = log["total_pick"].fillna("").str.startswith("Over")
    tres = np.where(over, t - log["total_line"], log["total_line"] - t)
    log["total_result"] = np.where(done, np.sign(tres), np.nan)
    ml_home = pd.Series([str(a).startswith(str(b)) for a, b in zip(log["ml_pick"].fillna(""), log["home"])], index=log.index)
    log["ml_result"] = np.where(done, np.where(ml_home, np.sign(m), -np.sign(m)), np.nan)
    for mk in ("spread", "total", "ml"):
        pay = american_payout(log[f"{mk}_price"].fillna(-110))
        r = log[f"{mk}_result"]
        log[f"{mk}_profit"] = np.where(r > 0, pay, np.where(r < 0, -1.0, np.where(r == 0, 0.0, np.nan)))
    mv = log["spread_home"] - log["close_spread_home"]
    log["spread_clv"] = np.where(home_side, mv, -mv)
    tmv = log["close_total"] - log["total_line"]
    log["total_clv"] = np.where(over, tmv, -tmv)
    return log


def record(log: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mk, name in (("spread", "Spread"), ("total", "Total"), ("ml", "Moneyline")):
        x = log[(log[f"{mk}_flag"] == True) & log[f"{mk}_profit"].notna()]  # noqa: E712
        if not len(x):
            continue
        rows.append({"market": name, "bets": len(x),
                     "record": f"{int((x[f'{mk}_result'] > 0).sum())}-{int((x[f'{mk}_result'] < 0).sum())}-{int((x[f'{mk}_result'] == 0).sum())}",
                     "units": float(x[f"{mk}_profit"].sum()), "roi": float(x[f"{mk}_profit"].mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    cfg = Config()
    today = pd.Timestamp(a.date).date() if a.date else datetime.now(ZoneInfo(TIMEZONE)).date()
    cur = season_of(today)
    if not a.no_fetch:
        fetch.fetch(list(range(FIRST_SEASON - 1, cur + 1)), refresh_current=cur)
    g, p = data.build()
    g = g[g["season"] >= FIRST_SEASON]
    dk = dk_lines.harvest(g.loc[g["completed"] & (g["season"] >= cur - 1), "game_id"]) if not a.no_fetch else (
        pd.read_parquet(DATA / "raw" / "dk_lines.parquet") if (DATA / "raw" / "dk_lines.parquet").exists() else pd.DataFrame())
    cal_path = DATA / "calibration.json"
    cal = {**DEFAULT_CAL, **(json.loads(cal_path.read_text()) if cal_path.exists() else {})}

    sl = live.slate(today)
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    picks, inj_out = pd.DataFrame(), pd.DataFrame()
    if len(sl):
        sl = sl[sl["state"] != "post"]
    if len(sl):
        g = add_slate_games(g, sl, today)
        inj = live.injuries()
        av, rep = live.availability(sl, latest_team(p, g), pd.Timestamp(today), inj)
        todays = g[g["game_id"].isin(sl["game_id"])].assign(completed=False)
        keep = g["completed"] & (g["date"] < pd.Timestamp(today))
        feats, _ = build_features(pd.concat([g[keep], todays]), p, cfg, pd.Timestamp(today), availability=av,
                                  verbose=False)
        m = pd.concat([g[keep], todays]).merge(feats, on="game_id")
        model = ScoreModel(cfg).fit(side_frame(m[m["completed"] & (m["season"] >= 2018)]))
        proj = game_projection(m[m["game_id"].isin(sl["game_id"])], model)
        picks = price_games(proj, sl, cal, cfg)
        picks["tip_local"] = pd.to_datetime(picks["tip"], utc=True).dt.tz_convert(TIMEZONE).dt.strftime("%-I:%M %p")
        picks["date"] = str(today)
        outs = rep.set_index(["game_id", "team"])["out"].to_dict()
        picks["out_home"] = [outs.get((r.game_id, r.home), 0) for r in picks.itertuples()]
        picks["out_away"] = [outs.get((r.game_id, r.away), 0) for r in picks.itertuples()]
        teams_today = set(picks["home"]) | set(picks["away"])
        if len(inj):
            inj_out = inj[inj["out"] & inj["team"].isin(teams_today)]
        picks["proj_home_tt"], picks["proj_away_tt"] = picks["proj_home"], picks["proj_away"]
        OUT.mkdir(exist_ok=True)
        cols = ["date", "tip_local", "away", "home", "proj_away", "proj_home", "proj_total", "proj_margin", "p_home_win",
                "spread_home", "spread_pick", "spread_edge", "spread_flag", "total_line", "total_pick", "total_edge",
                "total_flag", "ml_home", "ml_away", "ml_pick", "ml_edge", "ml_flag", "out_home", "out_away", "game_id"]
        picks[[c for c in cols if c in picks]].to_csv(OUT / "picks_today.csv", index=False)
        # log: first sighting of each game wins (lines frozen)
        logcols = ["date", "game_id", "home", "away", "proj_home", "proj_away", "proj_margin", "proj_total", "p_home_win",
                   "spread_home", "spread_pick", "spread_price", "spread_edge", "spread_flag", "total_line", "total_pick",
                   "total_price", "total_edge", "total_flag", "ml_pick", "ml_price", "ml_edge", "ml_flag"]
        new = picks[[c for c in logcols if c in picks]]
        if len(log):
            new = new[~new["game_id"].isin(log["game_id"])]
        log = pd.concat([log, new], ignore_index=True)
        print(picks[["away", "home", "proj_away", "proj_home", "spread_pick", "spread_edge", "total_pick", "total_edge",
                     "ml_pick", "ml_edge"]].to_string(index=False))
    else:
        print(f"no upcoming games on {today}")
    log = grade(log, g, dk)
    LOG.parent.mkdir(exist_ok=True)
    log.to_csv(LOG, index=False)
    report.write_dashboard(today, picks, record(log), inj_out, cal)


if __name__ == "__main__":
    main()
