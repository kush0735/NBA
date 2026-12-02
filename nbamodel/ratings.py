"""Opponent-adjusted, recency-weighted team ratings (ridge regression on per-possession results)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LN2 = np.log(2)


@dataclass
class TeamRatings:
    teams: list
    off: np.ndarray          # points per 100 poss above league, offense
    deff: np.ndarray         # points per 100 poss allowed above league (positive = bad defense)
    pace: np.ndarray         # possessions per 48 above league
    lg_ppp: float            # league points per 100 possessions
    lg_pace: float
    hca: float               # home edge in points per 100 for each side (margin effect = 2*hca)
    n_eff: np.ndarray        # weighted games behind each team's rating
    lu_k: float = 0.0        # points per 100 per unit of lineup-strength edge (ratings are net of lineups)

    def idx(self, t):
        return self.teams.index(t)


def fit_team_ratings(g: pd.DataFrame, asof: pd.Timestamp, teams: list, half_life: float, alpha: float,
                     window_days: int = 420, lineups: dict | None = None,
                     league_half_life: float | None = None) -> TeamRatings | None:
    """g: completed games strictly before `asof` (caller filters)."""
    h = g[(g["date"] < asof) & (g["date"] >= asof - pd.Timedelta(days=window_days))]
    if len(h) < 30:
        return None
    age = (asof - h["date"]).dt.days.to_numpy(float)
    w = np.exp(-LN2 * age / half_life)
    # playoffs carry information but are noisier for regular-season use; keep equal weight
    nT = len(teams)
    ti = {t: i for i, t in enumerate(teams)}
    hi = h["home"].map(ti).to_numpy()
    ai = h["away"].map(ti).to_numpy()
    home_flag = (~h["neutral"].to_numpy()).astype(float)
    poss = h["poss"].to_numpy(float)
    y_home = 100 * h["home_pts"].to_numpy(float) / poss
    y_away = 100 * h["away_pts"].to_numpy(float) / poss
    n = len(h)

    # offense/defense: 2 rows per game; columns [off 0..nT-1, def nT..2nT-1, home]
    rows = np.arange(2 * n)
    use_lu = lineups is not None and len(lineups) > 0
    X = np.zeros((2 * n, 2 * nT + 1 + int(use_lu)))
    X[rows[:n], hi] = 1
    X[rows[:n], nT + ai] = 1
    X[rows[:n], 2 * nT] = home_flag
    X[rows[n:], ai] = 1
    X[rows[n:], nT + hi] = 1
    X[rows[n:], 2 * nT] = -home_flag
    if use_lu:
        lh = np.array([lineups.get(k, (0.0, 0.0))[0] for k in h["game_id"]])
        la = np.array([lineups.get(k, (0.0, 0.0))[1] for k in h["game_id"]])
        X[rows[:n], -1] = lh - la
        X[rows[n:], -1] = la - lh
    y = np.concatenate([y_home, y_away])
    ww = np.concatenate([w, w])
    lg = float(np.average(y, weights=ww))
    pen = np.full(X.shape[1], alpha)
    pen[2 * nT] = 0.5
    if use_lu:
        pen[-1] = 0.5
    A = X.T @ (X * ww[:, None]) + np.diag(pen)
    b = np.linalg.solve(A, X.T @ (ww * (y - lg)))

    # pace: one row per game, both teams +1
    Xp = np.zeros((n, nT))
    Xp[np.arange(n), hi] = 1
    Xp[np.arange(n), ai] = 1
    yp = h["pace"].to_numpy(float)
    lgp = float(np.average(yp, weights=w))
    Ap = Xp.T @ (Xp * w[:, None]) + np.eye(nT) * alpha
    bp = np.linalg.solve(Ap, Xp.T @ (w * (yp - lgp)))

    if league_half_life:
        # league scoring level moves faster than team strength: re-center with a shorter memory
        wf = np.exp(-LN2 * age / league_half_life)
        lg = float(np.average(np.concatenate([y_home, y_away]), weights=np.concatenate([wf, wf])))
        lgp = float(np.average(yp, weights=wf))
    n_eff = np.bincount(hi, weights=w, minlength=nT) + np.bincount(ai, weights=w, minlength=nT)
    return TeamRatings(teams, b[:nT], b[nT:2 * nT], bp, lg, lgp, float(b[2 * nT]), n_eff,
                       float(b[-1]) if use_lu else 0.0)


class Elo:
    def __init__(self, k=20.0, hca=70.0, revert=0.75):
        self.k, self.hca, self.revert = k, hca, revert
        self.r: dict = {}
        self.season: dict = {}

    def get(self, t, season):
        if self.season.get(t) != season:
            self.r[t] = 1505 + self.revert * (self.r.get(t, 1505) - 1505)
            self.season[t] = season
        return self.r[t]

    def prob(self, h, a, season, neutral):
        d = self.get(h, season) - self.get(a, season) + (0 if neutral else self.hca)
        return d, 1 / (1 + 10 ** (-d / 400))

    def update(self, h, a, season, neutral, margin):
        d, p = self.prob(h, a, season, neutral)
        win = 1.0 if margin > 0 else 0.0
        mult = ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * (d if margin > 0 else -d))
        delta = self.k * mult * (win - p)
        self.r[h] += delta
        self.r[a] -= delta
