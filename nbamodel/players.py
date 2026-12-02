"""Player impact layer.

1. Pregame box-score rates for every player (time-decayed, shrunk toward league average).
2. Box prior: learn how box rates map to on-court net rating (fit on training seasons only).
3. Adjusted plus-minus: ridge regression of game net rating on player minutes, shrunk toward the box prior.
Team lineup strength = sum over available players of (projected minutes / 48) x player value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2)
RATE_STATS = ["pts", "tsa", "fg3m", "ast", "orb", "drb", "stl", "blk", "tov", "pf", "pm"]
SHRINK_MIN = 250.0


def pregame_rates(g: pd.DataFrame, p: pd.DataFrame, half_life: float) -> tuple[pd.DataFrame, dict]:
    """For each player-game row, per-36 rates using only earlier games. Also returns final state for live use."""
    p = p.merge(g[["game_id", "date", "poss", "minutes"]], on="game_id", how="inner")
    p = p.sort_values(["date", "game_id"]).reset_index(drop=True)
    p["tsa"] = p["fga"] + 0.44 * p["fta"]
    pids = p["pid"].astype("int64").to_numpy()
    uniq, pidx = np.unique(pids, return_inverse=True)
    vals = p[RATE_STATS].fillna(0).to_numpy(float)
    mins = p["min"].to_numpy(float)
    S = np.zeros((len(uniq), len(RATE_STATS)))
    M = np.zeros(len(uniq))
    out = np.full((len(p), len(RATE_STATS)), np.nan)
    out_min = np.zeros(len(p))
    dates = p["date"].to_numpy()
    starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    ends = np.r_[starts[1:], len(p)]
    last = None
    lg = np.zeros(len(RATE_STATS))
    lg_n = 0.0
    for s, e in zip(starts, ends):
        d = dates[s]
        if last is not None:
            f = np.exp(-LN2 * (d - last) / np.timedelta64(1, "D") / half_life)
            S *= f
            M *= f
        last = d
        ix = pidx[s:e]
        lgr = lg / max(lg_n, 1e-9) if lg_n > 0 else np.zeros(len(RATE_STATS))
        out[s:e] = 36 * (S[ix] + SHRINK_MIN * lgr) / (M[ix] + SHRINK_MIN)[:, None]
        out_min[s:e] = M[ix]
        played = mins[s:e] > 0
        np.add.at(S, ix[played], vals[s:e][played])
        np.add.at(M, ix[played], mins[s:e][played])
        lg = 0.995 * lg + vals[s:e][played].sum(0)
        lg_n = 0.995 * lg_n + mins[s:e][played].sum()
    r = pd.DataFrame(out, columns=[f"r_{c}" for c in RATE_STATS])
    r["exp_min"] = out_min
    state = {"pids": uniq, "S": S, "M": M, "lg": lg / max(lg_n, 1e-9), "last": last}
    return pd.concat([p, r], axis=1), state


def rates_from_state(state: dict, pids) -> np.ndarray:
    pos = {int(x): i for i, x in enumerate(state["pids"])}
    out = np.zeros((len(pids), len(RATE_STATS)))
    for k, pid in enumerate(pids):
        i = pos.get(int(pid))
        S = state["S"][i] if i is not None else 0
        M = state["M"][i] if i is not None else 0
        out[k] = 36 * (S + SHRINK_MIN * state["lg"]) / (M + SHRINK_MIN)
    return out


def _game_net(g):
    return 100 * g["margin"] / g["poss"]


def fit_box_prior(g: pd.DataFrame, pr: pd.DataFrame, until: pd.Timestamp, alpha: float = 50.0) -> np.ndarray:
    """Learn beta so that player value = beta . rates (per-36), from game-level net ratings before `until`."""
    gg = g[g["completed"] & (g["date"] < until)].set_index("game_id")
    x = pr[pr["game_id"].isin(gg.index) & (pr["min"] > 0)].copy()
    x["w"] = x["min"] / 48.0
    x["side"] = np.where(x["team"].to_numpy() == gg.loc[x["game_id"], "home"].to_numpy(), 1.0, -1.0)
    rc = [f"r_{c}" for c in RATE_STATS]
    F = x[rc].to_numpy() * (x["w"] * x["side"]).to_numpy()[:, None]
    agg = pd.DataFrame(F, columns=rc).groupby(x["game_id"].to_numpy()).sum()
    y = _game_net(gg.loc[agg.index])
    hf = (~gg.loc[agg.index, "neutral"]).astype(float).to_numpy()
    X = np.column_stack([agg.to_numpy(), hf])
    sd = X.std(0) + 1e-9
    Xs = X / sd
    A = Xs.T @ Xs + alpha * np.diag(np.r_[np.ones(len(rc)), 0.0])
    b = np.linalg.solve(A, Xs.T @ (y.to_numpy() - 0))
    return b[:-1] / sd[:-1]


def fit_box_prior_od(g: pd.DataFrame, pr: pd.DataFrame, until: pd.Timestamp, alpha: float = 50.0):
    """Offense/defense split: own players' rates -> own points per 100; opponents' rates -> points allowed."""
    gg = g[g["completed"] & (g["date"] < until)].set_index("game_id")
    x = pr[pr["game_id"].isin(gg.index) & (pr["min"] > 0)].copy()
    x["w"] = x["min"] / 48.0
    is_home = x["team"].to_numpy() == gg.loc[x["game_id"], "home"].to_numpy()
    rc = [f"r_{c}" for c in RATE_STATS]
    F = x[rc].to_numpy() * x["w"].to_numpy()[:, None]
    key = np.where(is_home, "h", "a")
    agg = pd.DataFrame(F, columns=rc).groupby([x["game_id"].to_numpy(), key]).sum()
    H = agg.xs("h", level=1)
    A = agg.xs("a", level=1).reindex(H.index)
    G = gg.loc[H.index]
    y = np.r_[100 * G["home_pts"] / G["poss"], 100 * G["away_pts"] / G["poss"]]
    hf = (~G["neutral"]).astype(float).to_numpy()
    X = np.vstack([np.column_stack([H.to_numpy(), A.to_numpy(), hf]),
                   np.column_stack([A.to_numpy(), H.to_numpy(), -hf])])
    # league scoring drifts by season: demean y within season
    season = np.r_[G["season"].to_numpy(), G["season"].to_numpy()]
    y = y - pd.Series(y).groupby(season).transform("mean").to_numpy()
    X = X - pd.DataFrame(X).groupby(season).transform("mean").to_numpy()
    sd = X.std(0) + 1e-9
    Xs = X / sd
    k = len(rc)
    Areg = Xs.T @ Xs + alpha * np.diag(np.r_[np.ones(2 * k), 0.0])
    b = np.linalg.solve(Areg, Xs.T @ y) / sd
    return b[:k], b[k:2 * k]          # beta_off (own rates), beta_def (opponent rates -> pts allowed)


def box_value(rates: np.ndarray, beta: np.ndarray, center: float) -> np.ndarray:
    return rates @ beta - center


def fit_apm(g: pd.DataFrame, p: pd.DataFrame, asof: pd.Timestamp, prior: dict, half_life: float, alpha: float,
            window_days: int = 800) -> dict:
    """Ridge adjusted plus-minus shrunk toward `prior` (pid -> value). Returns pid -> value."""
    gg = g[g["completed"] & (g["date"] < asof) & (g["date"] >= asof - pd.Timedelta(days=window_days))]
    if len(gg) < 200:
        return dict(prior)
    gi = pd.Series(np.arange(len(gg)), index=gg["game_id"].to_numpy())
    x = p[p["game_id"].isin(gi.index) & (p["min"] > 0)]
    pids = np.unique(x["pid"].astype("int64").to_numpy())
    pix = pd.Series(np.arange(len(pids)), index=pids)
    home = gg.set_index("game_id")["home"]
    side = np.where(x["team"].to_numpy() == home.loc[x["game_id"]].to_numpy(), 1.0, -1.0)
    r = gi.loc[x["game_id"]].to_numpy()
    c = pix.loc[x["pid"].astype("int64")].to_numpy()
    w_ent = side * x["min"].to_numpy(float) / 48.0
    from scipy import sparse
    X = sparse.csr_matrix((w_ent, (r, c)), shape=(len(gg), len(pids)))
    age = (asof - gg["date"]).dt.days.to_numpy(float)
    wt = np.exp(-LN2 * age / half_life) * np.sqrt(gg["poss"].to_numpy(float) / 100)
    hf = (~gg["neutral"]).astype(float).to_numpy()
    y = _game_net(gg).to_numpy(float)
    v0 = np.array([prior.get(int(q), -1.5) for q in pids])
    # unpenalized home term: absorb with a weighted mean of home games
    resid = y - X @ v0
    hca = float(np.sum(wt * hf * resid) / max(np.sum(wt * hf), 1e-9))
    resid = resid - hca * hf
    Xw = X.multiply(wt[:, None]).tocsr()
    A = (X.T @ Xw).toarray() + alpha * np.eye(len(pids))
    b = np.linalg.solve(A, Xw.T @ resid)
    out = dict(prior)
    out.update({int(q): float(v0[i] + b[i]) for i, q in enumerate(pids)})
    return out
