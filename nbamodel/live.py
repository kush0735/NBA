"""Today's slate from ESPN: games, DraftKings lines, rosters and injury report.

ESPN's public JSON is reachable from GitHub Actions. Every parser here is defensive: a missing field gives NaN
instead of crashing the daily run.
"""
from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from .config import ESPN_SITE, TEAMS

ODDS_COLS = ["spread_home", "total", "ml_home", "ml_away", "spread_home_price", "spread_away_price", "over_price",
             "under_price", "open_spread_home", "open_total"]
OUT_WORDS = ("out", "suspen", "doubt", "inactive")
HEADERS = {"User-Agent": "Mozilla/5.0 (nba-model)"}


def _get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            print(f"  ESPN retry {i + 1}: {url} {e}")
            time.sleep(2 * (i + 1))
    return {}


def _num(x):
    try:
        if isinstance(x, str):
            x = x.replace("+", "").strip()
            if x.lower() in ("even", "ev"):
                return 100.0
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def parse_odds(item: dict, home_id: str | None = None) -> dict:
    """One ESPN odds/pickcenter entry -> home spread, total, moneylines, prices (close/current preferred)."""
    o = {"book": (item.get("provider") or {}).get("name", "")}
    hto, ato = item.get("homeTeamOdds") or {}, item.get("awayTeamOdds") or {}
    spread = _num(item.get("spread"))
    # ESPN 'spread' is usually the home line; verify with the favorite flag when possible
    if not np.isnan(spread) and hto.get("favorite") is True and spread > 0:
        spread = -spread
    if not np.isnan(spread) and ato.get("favorite") is True and spread < 0:
        spread = -spread
    o["spread_home"] = spread
    o["total"] = _num(item.get("overUnder"))
    o["ml_home"], o["ml_away"] = _num(hto.get("moneyLine")), _num(ato.get("moneyLine"))
    o["spread_home_price"], o["spread_away_price"] = _num(hto.get("spreadOdds")), _num(ato.get("spreadOdds"))
    o["over_price"], o["under_price"] = _num(item.get("overOdds")), _num(item.get("underOdds"))
    # newer structure: pointSpread/total/moneyline with open/close
    ps, tt, ml = item.get("pointSpread") or {}, item.get("total") or {}, item.get("moneyline") or {}
    for when in ("close", "current"):
        h = (ps.get("home") or {}).get(when) or {}
        if h.get("line") is not None:
            o["spread_home"] = _num(h.get("line"))
            o["spread_home_price"] = _num(h.get("odds"))
            o["spread_away_price"] = _num(((ps.get("away") or {}).get(when) or {}).get("odds"))
            break
    for when in ("close", "current"):
        ov = (tt.get("over") or {}).get(when) or {}
        if ov.get("line") is not None:
            o["total"] = _num(str(ov.get("line")).lstrip("oOuU"))
            o["over_price"] = _num(ov.get("odds"))
            o["under_price"] = _num(((tt.get("under") or {}).get(when) or {}).get("odds"))
            break
    for when in ("close", "current"):
        h = (ml.get("home") or {}).get(when) or {}
        if h.get("odds") is not None:
            o["ml_home"] = _num(h.get("odds"))
            o["ml_away"] = _num(((ml.get("away") or {}).get(when) or {}).get("odds"))
            break
    for side in ("home", "away"):
        opn = ((ps.get(side) or {}).get("open") or {})
        if side == "home" and opn.get("line") is not None:
            o["open_spread_home"] = _num(opn.get("line"))
    opn = ((tt.get("over") or {}).get("open") or {})
    if opn.get("line") is not None:
        o["open_total"] = _num(str(opn.get("line")).lstrip("oOuU"))
    return o


def slate(d: date) -> pd.DataFrame:
    js = _get(f"{ESPN_SITE}/scoreboard", {"dates": d.strftime("%Y%m%d"), "limit": 100})
    rows = []
    for ev in js.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in teams or "away" not in teams:
            continue
        h, a = teams["home"]["team"], teams["away"]["team"]
        if h.get("abbreviation") not in TEAMS or a.get("abbreviation") not in TEAMS:
            continue
        r = {"game_id": int(ev["id"]), "tip": ev.get("date"), "home": h["abbreviation"], "away": a["abbreviation"],
             "home_team_id": h.get("id"), "away_team_id": a.get("id"),
             "state": ((ev.get("status") or {}).get("type") or {}).get("state", ""),
             "neutral": bool(comp.get("neutralSite", False)),
             "home_pts": _num(teams["home"].get("score")), "away_pts": _num(teams["away"].get("score"))}
        odds = comp.get("odds") or []
        if odds:
            r.update(parse_odds(odds[0]))
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in ODDS_COLS:
        if c not in df:
            df[c] = np.nan
    return df


def roster(team_id) -> list[int]:
    js = _get(f"{ESPN_SITE}/teams/{team_id}/roster")
    ath = js.get("athletes") or []
    # ESPN returns either a flat list or groups with 'items'
    flat = []
    for a in ath:
        flat.extend(a.get("items", [a]) if isinstance(a, dict) else [])
    return [int(a["id"]) for a in flat if a.get("id")]


def injuries() -> pd.DataFrame:
    js = _get(f"{ESPN_SITE}/injuries")
    rows = []
    for t in js.get("injuries", []):
        for inj in t.get("injuries", []):
            ath = inj.get("athlete") or {}
            aid = ath.get("id")
            if aid is None:
                link = ((ath.get("links") or [{}])[0]).get("href", "")
                aid = "".join(ch for ch in link.split("/id/")[-1].split("/")[0] if ch.isdigit()) or None
            rows.append({"pid": int(aid) if aid else None, "name": ath.get("displayName"),
                         "team": ((ath.get("team") or {}).get("abbreviation")) or t.get("displayName"),
                         "status": inj.get("status", ""), "detail": inj.get("shortComment", "")})
    df = pd.DataFrame(rows)
    if len(df):
        df["out"] = df["status"].str.lower().str.contains("|".join(OUT_WORDS))
    return df


def availability(sl: pd.DataFrame, last_team: dict, today: pd.Timestamp, inj: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """game_id -> {team: [pids]}: ESPN roster (fallback: recent box scores) minus players listed out."""
    out_ids = set(inj.loc[inj["out"], "pid"].dropna().astype(int)) if len(inj) else set()
    av, report = {}, []
    for r in sl.itertuples(index=False):
        av[r.game_id] = {}
        for team, tid in ((r.home, r.home_team_id), (r.away, r.away_team_id)):
            ros = roster(tid) if tid else []
            if not ros:
                ros = [q for q, (tm, dt) in last_team.items() if tm == team and (today - dt).days <= 30]
            keep = [q for q in ros if q not in out_ids]
            av[r.game_id][team] = keep
            report.append({"game_id": r.game_id, "team": team, "roster": len(ros), "out": len(ros) - len(keep)})
    return av, pd.DataFrame(report)
