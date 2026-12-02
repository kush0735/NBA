"""Walk-forward backtest: retrain every N days on games strictly before the window, predict the window."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import Config
from .model import (ScoreModel, american_payout, american_to_prob, game_projection, home_win_prob, p_over,
                    prob_to_american, side_frame)

TRAIN_FROM_SEASON = 2018


def walk_forward(m: pd.DataFrame, cfg: Config, start: str, end: str | None = None, verbose=True) -> pd.DataFrame:
    m = m.sort_values(["date", "game_id"])
    end_ts = pd.Timestamp(end) if end else m.loc[m["completed"], "date"].max() + pd.Timedelta(days=1)
    t = pd.Timestamp(start)
    preds = []
    while t < end_ts:
        nxt = t + pd.Timedelta(days=cfg.retrain_every_days)
        win = m[(m["date"] >= t) & (m["date"] < nxt) & m["completed"]]
        if len(win):
            tr = m[m["completed"] & (m["date"] < t) & (m["season"] >= TRAIN_FROM_SEASON)]
            model = ScoreModel(cfg).fit(side_frame(tr))
            pj = game_projection(win, model)
            preds.append(pj)
            if verbose:
                print(f"  {t.date()} trained on {len(tr)} games, predicted {len(win)}")
        t = nxt
    out = pd.concat(preds, ignore_index=True)
    return m.merge(out, on="game_id", how="inner")


def add_sds(bt: pd.DataFrame, lookback_games: int = 2500, floor_games: int = 600) -> pd.DataFrame:
    """Margin/total/team-total SDs from earlier out-of-sample errors only (expanding, lagged by date)."""
    bt = bt.sort_values(["date", "game_id"]).reset_index(drop=True)
    em = bt["margin"] - bt["proj_margin"]
    et = bt["total"] - bt["proj_total"]
    eh = bt["home_pts"] - bt["proj_home"]
    sdm, sdt, sdh = [], [], []
    dates = bt["date"].to_numpy()
    for i, d in enumerate(dates):
        prior = np.flatnonzero(dates < d)[-lookback_games:]
        if len(prior) < floor_games:
            sdm.append(np.nan); sdt.append(np.nan); sdh.append(np.nan)
        else:
            sdm.append(em.iloc[prior].std()); sdt.append(et.iloc[prior].std()); sdh.append(eh.iloc[prior].std())
    bt["sd_margin"], bt["sd_total"], bt["sd_team"] = sdm, sdt, sdh
    # win probability: logistic fit of outcomes on projected margin, using earlier games only
    ab = []
    y = (bt["margin"] > 0).astype(float).to_numpy()
    xm = bt["proj_margin"].to_numpy()
    cache = {}
    for i, d in enumerate(dates):
        if d not in cache:
            prior = np.flatnonzero(dates < d)[-lookback_games * 2:]
            cache[d] = fit_win_logit(xm[prior], y[prior]) if len(prior) >= floor_games else (np.nan, np.nan)
        ab.append(cache[d])
    bt["wp_a"], bt["wp_b"] = zip(*ab)
    return bt


def fit_win_logit(x, y):
    """P(home win) = 1 / (1 + exp(-(a + b * proj_margin))); Newton steps, tiny ridge."""
    a, b = 0.0, 0.12
    for _ in range(25):
        z = np.clip(a + b * x, -30, 30)
        p = 1 / (1 + np.exp(-z))
        w = p * (1 - p)
        g = np.array([np.sum(y - p), np.sum((y - p) * x) - 1e-3 * b])
        H = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x) + 1e-3]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


def win_prob(bt):
    return 1 / (1 + np.exp(-(bt["wp_a"] + bt["wp_b"] * bt["proj_margin"])))


def market_win_model(m: pd.DataFrame, until: str) -> float:
    """sigma s.t. P(home win) = Phi(-close_spread / sigma), fit on games before `until` (for synthetic ML prices)."""
    x = m[m["completed"] & m["close_spread"].notna() & (m["date"] < until)]
    best, bs = None, 1e9
    for s in np.arange(9, 16, 0.1):
        p = np.clip(norm.cdf(-x["close_spread"] / s), 1e-4, 1 - 1e-4)
        y = (x["margin"] > 0).astype(float)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if ll < bs:
            best, bs = s, ll
    return float(best)


def evaluate(bt: pd.DataFrame, cfg: Config, mkt_sigma: float) -> dict:
    b = bt.dropna(subset=["sd_margin"]).copy()
    has_line = b["close_spread"].notna() & b["close_total"].notna()
    b = b[has_line].copy()
    juice_pay = american_payout(cfg.spread_juice)
    be = 1 / (1 + juice_pay)

    # ---- spread ----
    line = b["close_spread"]                    # home line
    hw, hp = p_over(b["proj_margin"], b["sd_margin"], -line)
    hl = 1 - hw - hp
    b["p_home_cover"] = hw / (hw + hl)
    b["spread_side"] = np.where(b["p_home_cover"] >= 0.5, "home", "away")
    b["spread_p"] = np.maximum(b["p_home_cover"], 1 - b["p_home_cover"])
    b["spread_edge"] = b["spread_p"] - be
    res = b["margin"] + line
    side_res = np.where(b["spread_side"] == "home", res, -res)
    b["spread_result"] = np.sign(side_res)
    b["spread_profit"] = np.where(side_res > 0, juice_pay, np.where(side_res < 0, -1.0, 0.0))

    # ---- total ----
    ow, op = p_over(b["proj_total"], b["sd_total"], b["close_total"])
    ul = 1 - ow - op
    b["p_over"] = ow / (ow + ul)
    b["total_side"] = np.where(b["p_over"] >= 0.5, "over", "under")
    b["total_p"] = np.maximum(b["p_over"], 1 - b["p_over"])
    b["total_edge"] = b["total_p"] - be
    tres = b["total"] - b["close_total"]
    tside = np.where(b["total_side"] == "over", tres, -tres)
    b["total_result"] = np.sign(tside)
    b["total_profit"] = np.where(tside > 0, juice_pay, np.where(tside < 0, -1.0, 0.0))

    # ---- moneyline (market prices synthesized from closing spread + typical vig) ----
    b["p_home_win"] = win_prob(b)
    b["mkt_p_home"] = norm.cdf(-line / mkt_sigma)
    over = 1 + cfg.vig_ml_overround
    b["ml_home_price"] = prob_to_american(np.clip(b["mkt_p_home"] * over, 0.01, 0.99))
    b["ml_away_price"] = prob_to_american(np.clip((1 - b["mkt_p_home"]) * over, 0.01, 0.99))
    ev_h = b["p_home_win"] * american_payout(b["ml_home_price"]) - (1 - b["p_home_win"])
    ev_a = (1 - b["p_home_win"]) * american_payout(b["ml_away_price"]) - b["p_home_win"]
    b["ml_side"] = np.where(ev_h >= ev_a, "home", "away")
    b["ml_p"] = np.where(b["ml_side"] == "home", b["p_home_win"], 1 - b["p_home_win"])
    b["ml_price"] = np.where(b["ml_side"] == "home", b["ml_home_price"], b["ml_away_price"])
    b["ml_edge"] = b["ml_p"] - american_to_prob(b["ml_price"])
    won = np.where(b["ml_side"] == "home", b["margin"] > 0, b["margin"] < 0)
    b["ml_profit"] = np.where(won, american_payout(b["ml_price"]), -1.0)

    # ---- team totals (market implied from spread + total) ----
    b["mkt_home_tt"] = (b["close_total"] - line) / 2
    b["mkt_away_tt"] = (b["close_total"] + line) / 2
    return b


def summarize(b: pd.DataFrame, label: str) -> dict:
    y = (b["margin"] > 0).astype(float)

    def ll(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    s = {"label": label, "games": int(len(b)),
         "margin_mae_model": float((b["margin"] - b["proj_margin"]).abs().mean()),
         "margin_mae_market": float((b["margin"] + b["close_spread"]).abs().mean()),
         "total_mae_model": float((b["total"] - b["proj_total"]).abs().mean()),
         "total_mae_market": float((b["total"] - b["close_total"]).abs().mean()),
         "team_total_mae_model": float(pd.concat([b["home_pts"] - b["proj_home"], b["away_pts"] - b["proj_away"]]).abs().mean()),
         "team_total_mae_market": float(pd.concat([b["home_pts"] - b["mkt_home_tt"], b["away_pts"] - b["mkt_away_tt"]]).abs().mean()),
         "winner_acc_model": float(((b["p_home_win"] > 0.5) == (y > 0)).mean()),
         "winner_acc_market": float(((b["mkt_p_home"] > 0.5) == (y > 0)).mean()),
         "logloss_model": ll(b["p_home_win"]), "logloss_market": ll(b["mkt_p_home"]),
         "brier_model": float(np.mean((b["p_home_win"] - y) ** 2)),
         "brier_market": float(np.mean((b["mkt_p_home"] - y) ** 2))}
    s["bets"] = {}
    for mk in ("spread", "total", "ml"):
        for thr in (0.0, 0.02, 0.03, 0.05, 0.08):
            x = b[b[f"{mk}_edge"] >= thr]
            if mk != "ml":
                dec = x[x[f"{mk}_result"] != 0]
                wr = float((dec[f"{mk}_result"] > 0).mean()) if len(dec) else np.nan
                rec = f"{int((x[f'{mk}_result'] > 0).sum())}-{int((x[f'{mk}_result'] < 0).sum())}-{int((x[f'{mk}_result'] == 0).sum())}"
            else:
                wr = float((x["ml_profit"] > 0).mean()) if len(x) else np.nan
                rec = f"{int((x['ml_profit'] > 0).sum())}-{int((x['ml_profit'] < 0).sum())}"
            s["bets"][f"{mk}>= {thr:.0%}"] = {"n": int(len(x)), "record": rec, "win%": wr,
                                              "units": float(x[f"{mk}_profit"].sum()),
                                              "roi": float(x[f"{mk}_profit"].mean()) if len(x) else np.nan}
    return s


def calibration_table(b: pd.DataFrame, col="p_home_win", bins=10) -> pd.DataFrame:
    y = (b["margin"] > 0).astype(float)
    q = pd.cut(b[col], np.linspace(0, 1, bins + 1))
    return pd.DataFrame({"pred": b[col], "won": y, "bin": q}).groupby("bin", observed=True).agg(
        games=("won", "size"), predicted=("pred", "mean"), actual=("won", "mean")).reset_index()


def bootstrap_roi(profit: pd.Series, n=2000, seed=0):
    r = np.random.default_rng(seed)
    v = profit.to_numpy()
    if len(v) == 0:
        return (np.nan, np.nan)
    sims = r.choice(v, (n, len(v))).mean(1)
    return float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))


def evaluate_dk(b: pd.DataFrame, dk: pd.DataFrame) -> pd.DataFrame:
    """Real DraftKings prices (2025-26 on): bet at the OPEN line, grade, and measure closing-line value."""
    d = dk[dk["found"] == True].drop(columns=["found"]).rename(columns={"total": "dk_total_close"})  # noqa: E712
    x = b.merge(d, on="game_id", how="inner")
    x = x.dropna(subset=["spread_home", "dk_total_close", "sd_margin"]).copy()
    if "p_home_win" not in x:
        x["p_home_win"] = win_prob(x)
    if not len(x):
        return x
    for col in ("open_spread_home", "open_total"):
        if col not in x:
            x[col] = np.nan
    x["open_spread_home"] = x["open_spread_home"].fillna(x["spread_home"])
    x["open_total"] = x["open_total"].fillna(x["dk_total_close"])
    # spread at open
    hw, hp = p_over(x["proj_margin"], x["sd_margin"], -x["open_spread_home"])
    p_home = hw / (hw + (1 - hw - hp))
    x["dk_spread_side"] = np.where(p_home >= 0.5, "home", "away")
    x["dk_spread_p"] = np.maximum(p_home, 1 - p_home)
    x["dk_spread_edge"] = x["dk_spread_p"] - 110 / 210
    res = x["margin"] + x["open_spread_home"]
    sres = np.where(x["dk_spread_side"] == "home", res, -res)
    x["dk_spread_profit"] = np.where(sres > 0, 100 / 110, np.where(sres < 0, -1.0, 0.0))
    # CLV in points: did the line move toward the model's side between open and close?
    mv = x["open_spread_home"] - x["spread_home"]          # >0: home became more favored
    x["dk_spread_clv"] = np.where(x["dk_spread_side"] == "home", mv, -mv)
    # total at open
    ow, op = p_over(x["proj_total"], x["sd_total"], x["open_total"])
    p_o = ow / (ow + (1 - ow - op))
    x["dk_total_side"] = np.where(p_o >= 0.5, "over", "under")
    x["dk_total_p"] = np.maximum(p_o, 1 - p_o)
    x["dk_total_edge"] = x["dk_total_p"] - 110 / 210
    tr = x["home_pts"] + x["away_pts"] - x["open_total"]
    tres = np.where(x["dk_total_side"] == "over", tr, -tr)
    x["dk_total_profit"] = np.where(tres > 0, 100 / 110, np.where(tres < 0, -1.0, 0.0))
    tmv = x["dk_total_close"] - x["open_total"]
    x["dk_total_clv"] = np.where(x["dk_total_side"] == "over", tmv, -tmv)
    # moneyline at real closing prices
    ok = x["ml_home"].notna() & x["ml_away"].notna()
    x = x[ok].copy()
    ph = x["p_home_win"]
    ev_h = ph * american_payout(x["ml_home"]) - (1 - ph)
    ev_a = (1 - ph) * american_payout(x["ml_away"]) - ph
    x["dk_ml_side"] = np.where(ev_h >= ev_a, "home", "away")
    price = np.where(x["dk_ml_side"] == "home", x["ml_home"], x["ml_away"])
    p_side = np.where(x["dk_ml_side"] == "home", ph, 1 - ph)
    q_h, q_a = american_to_prob(x["ml_home"]), american_to_prob(x["ml_away"])
    x["dk_mkt_p_home"] = q_h / (q_h + q_a)
    x["dk_ml_edge"] = p_side - american_to_prob(price)
    won = np.where(x["dk_ml_side"] == "home", x["margin"] > 0, x["margin"] < 0)
    x["dk_ml_profit"] = np.where(won, american_payout(price), -1.0)
    return x
