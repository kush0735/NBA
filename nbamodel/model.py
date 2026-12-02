"""Score model: each team's points from a structural ratings projection, a ridge layer, and a LightGBM correction.

Every game becomes two rows (one per team, 'own' vs 'opp'), so home/away are modeled consistently.
Outputs are each team's expected points; margin, total and all bet probabilities come from the joint
distribution of the two scores (normal, with covariance learned from out-of-sample errors).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import Config
from .features import FF

SIDE_COLS = ["off", "def", "pace", "neff", "lineup", "lineup_delta", "lineup_off", "lineup_def",
             "lineup_off_delta", "lineup_def_delta", "top_value", "rest", "b2b", "g7", "travel",
             "tz", "gp"] + [f"o_{k}" for k in FF] + [f"d_{k}" for k in FF]


def side_frame(m: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game: own = the scoring team."""
    out = []
    for own, opp, hsign in (("home", "away", 1.0), ("away", "home", -1.0)):
        x = pd.DataFrame({"game_id": m["game_id"].to_numpy(), "is_home": hsign > 0})
        for c in SIDE_COLS:
            x[f"own_{c}"] = m[f"{own}_{c}"].to_numpy()
            x[f"opp_{c}"] = m[f"{opp}_{c}"].to_numpy()
        neutral = m["neutral"].to_numpy()
        x["home"] = np.where(neutral > 0, 0.0, hsign)
        x["elo"] = hsign * m["elo_diff"].to_numpy()
        x["altitude_away"] = np.where(hsign < 0, m["altitude"].to_numpy(), 0.0) / 1000
        for c in ("lg_ppp", "lg_pace", "hca", "lu_k", "playoffs", "month"):
            x[c] = m[c].to_numpy()
        # structural projection from ratings
        poss = x["lg_pace"] + x["own_pace"] + x["opp_pace"]
        ppp = (x["lg_ppp"] + x["own_off"] + x["opp_def"] + x["home"] * x["hca"]
               + x["lu_k"] * (x["own_lineup"] - x["opp_lineup"]))
        x["proj_poss"] = poss
        x["struct_ppp"] = ppp
        x["struct_pts"] = poss * ppp / 100
        x["lineup_edge"] = x["own_lineup"] - x["opp_lineup"]
        x["lineup_delta_edge"] = x["own_lineup_delta"] - x["opp_lineup_delta"]
        if "home_pts" in m:
            x["pts"] = (m["home_pts"] if own == "home" else m["away_pts"]).to_numpy()
            x["poss"] = m["poss"].to_numpy()
        out.append(x)
    return pd.concat(out, ignore_index=True)


BASE = ["proj_poss", "lineup_edge", "lineup_delta_edge", "own_lineup", "opp_lineup", "own_lineup_off",
        "opp_lineup_def", "own_lineup_off_delta", "opp_lineup_def_delta", "home", "elo",
        "own_b2b", "opp_b2b", "own_rest", "opp_rest", "own_travel", "opp_travel", "altitude_away", "own_g7",
        "opp_g7", "playoffs"]
GBM = BASE + ["struct_pts"] + [c for c in [f"own_{s}" for s in SIDE_COLS] + [f"opp_{s}" for s in SIDE_COLS]
              if c not in BASE] + ["lg_ppp", "lg_pace", "month", "own_tz", "opp_tz"]
GBM = list(dict.fromkeys(GBM))


class ScoreModel:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, sf: pd.DataFrame):
        sf = sf.dropna(subset=["pts"] + BASE)
        X = sf[BASE].to_numpy(float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        # learn a correction to the structural projection so league-wide scoring shifts pass straight through
        y = sf["pts"].to_numpy(float) - sf["struct_pts"].to_numpy(float)
        self.b0_ = y.mean()
        A = Z.T @ Z + 25.0 * np.eye(Z.shape[1])
        self.b_ = np.linalg.solve(A, Z.T @ (y - self.b0_))
        resid = sf["pts"].to_numpy(float) - self._lin(sf)
        self.gbm_ = None
        if self.cfg.ml_blend > 0:
            import lightgbm as lgb
            self.gbm_ = lgb.LGBMRegressor(**self.cfg.lgb_params)
            self.gbm_.fit(sf[GBM].astype(float), resid)
        return self

    def _lin(self, sf):
        Z = (sf[BASE].to_numpy(float) - self.mu_) / self.sd_
        return sf["struct_pts"].to_numpy(float) + self.b0_ + Z @ self.b_

    def predict(self, sf: pd.DataFrame) -> np.ndarray:
        p = self._lin(sf)
        if self.gbm_ is not None:
            p = p + self.cfg.ml_blend * self.gbm_.predict(sf[GBM].astype(float))
        return p

    def coef_table(self):
        return pd.Series(self.b_ / self.sd_, index=BASE)


def game_projection(m: pd.DataFrame, model: ScoreModel) -> pd.DataFrame:
    sf = side_frame(m)
    sf["pred"] = model.predict(sf.fillna(sf.median(numeric_only=True)))
    h = sf[sf["is_home"]].set_index("game_id")["pred"]
    a = sf[~sf["is_home"]].set_index("game_id")["pred"]
    out = pd.DataFrame({"proj_home": h, "proj_away": a.reindex(h.index)})
    out["proj_margin"] = out["proj_home"] - out["proj_away"]
    out["proj_total"] = out["proj_home"] + out["proj_away"]
    return out.reset_index()


# ---------------- probabilities ----------------

def p_over(mu, sd, line):
    """P(X > line) for an integer-valued score, with pushes on whole-number lines. Returns (win, push)."""
    line = np.asarray(line, float)
    whole = np.isclose(line, np.round(line))
    win = np.where(whole, 1 - norm.cdf((line + 0.5 - mu) / sd), 1 - norm.cdf((line - mu) / sd))
    push = np.where(whole, norm.cdf((line + 0.5 - mu) / sd) - norm.cdf((line - 0.5 - mu) / sd), 0.0)
    return win, push


def home_win_prob(mu_margin, sd):
    return 1 - norm.cdf((0 - mu_margin) / sd)


def american_to_prob(a):
    a = np.asarray(a, float)
    return np.where(a < 0, -a / (-a + 100), 100 / (a + 100))


def american_payout(a):
    a = np.asarray(a, float)
    return np.where(a < 0, 100 / -a, a / 100)


def prob_to_american(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)
