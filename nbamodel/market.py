"""Line-movement and betting-splits tracker.

Every run (every ~15 minutes on GitHub Actions) takes a snapshot of each NBA game on today's and tomorrow's
slate: DraftKings line + price for spread / total / moneyline (ESPN, which also carries the opening line) and
DraftKings % of handle and % of bets per side (DraftKings Network). The snapshot history is then scanned for
sharp-money patterns:

  RLM          the line moved toward a side that has a minority of the tickets (reverse line movement)
  MONEY>BETS   a side's share of the money is well above its share of the tickets (bigger bettors on it)
  STEAM        a sudden move of a point or more within an hour
  BIG MOVE     a large move from the opener
  MODEL        the model's own projection agrees with the side

Each side gets a sharp score; sides scoring 4+ are flagged, logged once with the line at the time of the flag,
and graded after the game (result at the flagged line, and closing-line value).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import DATA, OUT, TIMEZONE
from .model import american_to_prob

MDIR = DATA / "market"
SNAP = MDIR / "snapshots"
FLAGS = MDIR / "flags_log.csv"

# thresholds: spread & total in points, moneyline in implied-probability points (0.03 = 3%)
MOVE_MIN = {"spread": 0.5, "total": 1.0, "ml": 0.02}
STEAM = {"spread": 1.0, "total": 1.5, "ml": 0.04}
BIG = {"spread": 1.5, "total": 3.0, "ml": 0.06}
STEAM_WINDOW_MIN = 75
FLAG_SCORE = 4.0
STRONG_SCORE = 6.0
PTS_PER_PROB = 1 / 0.03       # ~3% cover probability per point near the middle of an NBA spread/total


# ------------------------------------------------------------------ snapshot
def snapshot(slate: pd.DataFrame, splits: pd.DataFrame, ts: datetime) -> pd.DataFrame:
    """One row per game x market x side."""
    rows = []
    for g in slate.itertuples(index=False):
        sp = splits[(splits["home"] == g.home) & (splits["away"] == g.away)] if len(splits) else splits
        tip = pd.Timestamp(g.tip)
        tip = (tip.tz_convert(TIMEZONE) if tip.tzinfo else tip.tz_localize("UTC").tz_convert(TIMEZONE)).tz_localize(None)
        base = {"ts": ts.strftime("%Y-%m-%d %H:%M"), "game_id": int(g.game_id), "game_date": str(tip.date()),
                "tip": tip.strftime("%Y-%m-%d %H:%M"), "away": g.away, "home": g.home, "state": g.state}

        def split(mk, side):
            x = sp[(sp["market"] == mk) & (sp["side"] == side)] if len(sp) else sp
            if not len(x):
                return np.nan, np.nan, np.nan, np.nan
            r = x.iloc[0]
            return r["handle"], r["bets"], r.get("line", np.nan), r.get("odds", np.nan)

        # spread (line stored from home perspective for both sides, price per side)
        for side in ("home", "away"):
            h, b, sl, so = split("spread", side)
            espn_line = getattr(g, "spread_home", np.nan)
            line_home = espn_line if pd.notna(espn_line) else (sl if side == "home" else -sl if pd.notna(sl) else np.nan)
            if pd.notna(sl):          # DraftKings Network line is fresher when present
                line_home = sl if side == "home" else -sl
            price = so if pd.notna(so) else getattr(g, f"spread_{side}_price", np.nan)
            rows.append({**base, "market": "spread", "side": side, "line": line_home, "price": price,
                         "open_line": getattr(g, "open_spread_home", np.nan), "handle": h, "bets": b})
        for side in ("over", "under"):
            h, b, sl, so = split("total", side)
            line = sl if pd.notna(sl) else getattr(g, "total", np.nan)
            price = so if pd.notna(so) else getattr(g, f"{side}_price", np.nan)
            rows.append({**base, "market": "total", "side": side, "line": line, "price": price,
                         "open_line": getattr(g, "open_total", np.nan), "handle": h, "bets": b})
        for side in ("home", "away"):
            h, b, _, so = split("ml", side)
            price = so if pd.notna(so) else getattr(g, f"ml_{side}", np.nan)
            rows.append({**base, "market": "ml", "side": side, "line": np.nan, "price": price,
                         "open_line": np.nan, "handle": h, "bets": b})
    return pd.DataFrame(rows)


def save_snapshot(snap: pd.DataFrame) -> None:
    SNAP.mkdir(parents=True, exist_ok=True)
    for d, part in snap.groupby("game_date"):
        p = SNAP / f"{d}.csv"
        part.to_csv(p, mode="a", header=not p.exists(), index=False)


def load_history(dates) -> pd.DataFrame:
    fr = [pd.read_csv(SNAP / f"{d}.csv") for d in dates if (SNAP / f"{d}.csv").exists()]
    if not fr:
        return pd.DataFrame()
    h = pd.concat(fr, ignore_index=True)
    h["ts"] = pd.to_datetime(h["ts"])
    return h.sort_values("ts")


# ------------------------------------------------------------------ signals
def _devig_home(price_home, price_away):
    ph, pa = american_to_prob(price_home), american_to_prob(price_away)
    return ph / (ph + pa)


def market_series(h: pd.DataFrame, mk: str) -> pd.DataFrame:
    """Per snapshot: an 'effective line' where a move toward side A (home / over) is positive."""
    x = h[h["market"] == mk]
    a_side, b_side = ("over", "under") if mk == "total" else ("home", "away")
    A = x[x["side"] == a_side].set_index("ts")
    B = x[x["side"] == b_side].set_index("ts")
    s = pd.DataFrame({"line": A["line"], "price_a": A["price"], "price_b": B["price"].reindex(A.index),
                      "handle_a": A["handle"], "bets_a": A["bets"],
                      "handle_b": B["handle"].reindex(A.index), "bets_b": B["bets"].reindex(A.index)})
    pa = _devig_home(s["price_a"].fillna(-110), s["price_b"].fillna(-110))
    if mk == "ml":
        s["eff"] = pa                                     # home win probability: up = money on home
    elif mk == "spread":
        s["eff"] = -s["line"] + (pa - 0.5) * PTS_PER_PROB     # home line falling (more negative) = money on home
    else:
        s["eff"] = s["line"] + (pa - 0.5) * PTS_PER_PROB      # total rising = money on over
    return s.dropna(subset=["eff"])


def score_game(h: pd.DataFrame, model_sides: dict | None = None) -> list[dict]:
    """Signals and sharp score for each market/side of one game."""
    out = []
    model_sides = model_sides or {}
    for mk in ("spread", "total", "ml"):
        s = market_series(h, mk)
        if not len(s):
            continue
        a_side, b_side = ("over", "under") if mk == "total" else ("home", "away")
        first, last = s.iloc[0], s.iloc[-1]
        x = h[h["market"] == mk]
        open_line = x["open_line"].dropna()
        # movement since the opener: prefer ESPN's DraftKings opener when present
        if mk == "spread" and len(open_line):
            eff_open = -open_line.iloc[0]
        elif mk == "total" and len(open_line):
            eff_open = open_line.iloc[0]
        else:
            eff_open = first["eff"]
        move = last["eff"] - eff_open
        t_now = s.index[-1]
        recent = s[s.index >= t_now - timedelta(minutes=STEAM_WINDOW_MIN)]
        steam_move = last["eff"] - recent["eff"].iloc[0] if len(recent) > 1 else 0.0
        for side, sign, hcol, bcol in ((a_side, 1, "handle_a", "bets_a"), (b_side, -1, "handle_b", "bets_b")):
            handle, bets = last[hcol], last[bcol]
            reasons, score = [], 0.0
            toward = sign * move                  # >0: the line has moved toward this side (it got more expensive)
            if toward >= MOVE_MIN[mk] and pd.notna(bets) and bets < 45:
                score += 3
                reasons.append(f"RLM: line moved toward it with only {bets:.0f}% of bets")
            if pd.notna(handle) and pd.notna(bets):
                gap = handle - bets
                if gap >= 10 and handle >= 40:
                    pts = 1 if gap < 20 else (2 if gap < 30 else 3)
                    score += pts
                    reasons.append(f"MONEY>BETS: {handle:.0f}% of money vs {bets:.0f}% of bets")
            if sign * steam_move >= STEAM[mk]:
                score += 2
                reasons.append(f"STEAM: moved {_fmt_move(mk, abs(steam_move))} in the last {STEAM_WINDOW_MIN} min")
            if toward >= BIG[mk]:
                score += 1
                reasons.append(f"BIG MOVE: {_fmt_move(mk, toward)} toward it since open")
            if score > 0 and model_sides.get(mk) == side:
                score += 1
                reasons.append("MODEL agrees")
            public = pd.notna(bets) and bets >= 75
            out.append({"market": mk, "side": side, "score": score, "reasons": "; ".join(reasons),
                        "handle": handle, "bets": bets, "move_toward": toward, "steam_toward": sign * steam_move,
                        "public": public, "line_now": last["line"],
                        "price_now": last["price_a"] if sign > 0 else last["price_b"],
                        "open_eff": eff_open, "eff_now": last["eff"], "snaps": len(s)})
    return out


def _fmt_move(mk, v):
    return f"{v * 100:.1f}% win prob" if mk == "ml" else f"{v:.1f} pts"


# ------------------------------------------------------------------ flags log + grading
def update_flags(scores: pd.DataFrame, ts: datetime) -> pd.DataFrame:
    log = pd.read_csv(FLAGS) if FLAGS.exists() else pd.DataFrame()
    new = scores[scores["score"] >= FLAG_SCORE].copy()
    if len(new):
        new["flag_ts"] = ts.strftime("%Y-%m-%d %H:%M")
        new["key"] = new["game_id"].astype(str) + "|" + new["market"] + "|" + new["side"]
        if len(log):
            seen = set(log["key"])
            # keep the first flag; update the peak score on later runs
            peak = new.set_index("key")["score"]
            log["max_score"] = [max(m, peak.get(k, m)) for k, m in zip(log["key"], log["max_score"])]
            new = new[~new["key"].isin(seen)]
        new["max_score"] = new["score"]
        cols = ["key", "flag_ts", "game_id", "game_date", "tip", "away", "home", "market", "side", "score",
                "max_score", "reasons", "handle", "bets", "line_now", "price_now", "eff_now"]
        log = pd.concat([log, new[cols]], ignore_index=True)
    if len(log):
        FLAGS.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(FLAGS, index=False)
    return log, new if len(new) else pd.DataFrame()


def grade_flags(results: pd.DataFrame) -> pd.DataFrame:
    """results: game_id, home_pts, away_pts. Adds closing line (last snapshot before tip) and outcome."""
    if not FLAGS.exists():
        return pd.DataFrame()
    log = pd.read_csv(FLAGS)
    log = log.drop(columns=[c for c in ("home_pts", "away_pts", "close_eff", "clv", "result", "profit") if c in log])
    log = log.merge(results[["game_id", "home_pts", "away_pts"]], on="game_id", how="left")
    closes = {}
    for d in log["game_date"].unique():
        h = load_history([d])
        if not len(h):
            continue
        for (gid, mk), x in h.groupby(["game_id", "market"]):
            tip = pd.to_datetime(x["tip"].iloc[0])
            pre = x[x["ts"] <= tip]
            s = market_series(pre if len(pre) else x, mk)
            if len(s):
                closes[(gid, mk)] = s["eff"].iloc[-1]
    sign = np.where(log["side"].isin(["home", "over"]), 1.0, -1.0)
    log["close_eff"] = [closes.get((g, m), np.nan) for g, m in zip(log["game_id"], log["market"])]
    log["clv"] = sign * (log["close_eff"] - log["eff_now"])        # >0: line kept moving our way after the flag
    m = log["home_pts"] - log["away_pts"]
    t = log["home_pts"] + log["away_pts"]
    res = np.full(len(log), np.nan)
    sp = log["market"] == "spread"
    hl = log["line_now"]
    res = np.where(sp & (log["side"] == "home"), np.sign(m + hl), res)
    res = np.where(sp & (log["side"] == "away"), np.sign(-(m + hl)), res)
    res = np.where((log["market"] == "total") & (log["side"] == "over"), np.sign(t - log["line_now"]), res)
    res = np.where((log["market"] == "total") & (log["side"] == "under"), np.sign(log["line_now"] - t), res)
    res = np.where((log["market"] == "ml") & (log["side"] == "home"), np.sign(m), res)
    res = np.where((log["market"] == "ml") & (log["side"] == "away"), np.sign(-m), res)
    log["result"] = np.where(log["home_pts"].notna(), res, np.nan)
    pay = np.where(log["price_now"] < 0, 100 / -log["price_now"].fillna(-110), log["price_now"].fillna(-110) / 100)
    log["profit"] = np.where(log["result"] > 0, pay, np.where(log["result"] < 0, -1.0,
                                                              np.where(log["result"] == 0, 0.0, np.nan)))
    log.to_csv(FLAGS, index=False)
    return log


def model_sides_today() -> dict:
    """game_id -> {market: side} from the model's picks file, if today's exists."""
    p = OUT / "picks_today.csv"
    if not p.exists():
        return {}
    x = pd.read_csv(p)
    out = {}
    for r in x.itertuples(index=False):
        d = {}
        if isinstance(r.spread_pick, str) and r.spread_pick:
            d["spread"] = "home" if r.spread_pick.startswith(r.home) else "away"
        if isinstance(r.total_pick, str) and r.total_pick:
            d["total"] = "over" if r.total_pick.startswith("Over") else "under"
        out[int(r.game_id)] = d
    return out


def now_et() -> datetime:
    return datetime.now(ZoneInfo(TIMEZONE)).replace(second=0, microsecond=0, tzinfo=None)
