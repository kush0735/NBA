"""One forward pass over the schedule that produces point-in-time features for every game.

Everything a game's features use comes from games strictly before that game's date. Player availability for
finished games = players who logged minutes (a proxy for the final injury report, which the closing line also
knows). For upcoming games, availability comes from ESPN's injury report (live.py).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import ARENAS, Config
from .players import RATE_STATS, fit_apm, fit_box_prior, fit_box_prior_od, pregame_rates
from .ratings import Elo, fit_team_ratings

FF = ["efg", "tovr", "orbr", "ftr", "ppp", "fg3r"]


def _ff(g, side):
    o, d = side, ("away" if side == "home" else "home")
    poss = g["poss"]
    return pd.DataFrame({
        "efg": (g[f"{o}_fgm"] + 0.5 * g[f"{o}_fg3m"]) / g[f"{o}_fga"],
        "tovr": g[f"{o}_tov"] / poss,
        "orbr": g[f"{o}_orb"] / (g[f"{o}_orb"] + g[f"{d}_drb"]),
        "ftr": g[f"{o}_ftm"] / g[f"{o}_fga"],
        "ppp": 100 * g[f"{o}_pts"] / poss,
        "fg3r": g[f"{o}_fg3a"] / g[f"{o}_fga"],
    })


def haversine(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(x))


def build_features(g: pd.DataFrame, p: pd.DataFrame, cfg: Config, box_until: pd.Timestamp,
                   availability: dict | None = None, verbose=True, known_lineups: bool = True):
    """Returns (features DataFrame, live_state). availability: game_id -> {team: [pids]} for unplayed games."""
    availability = availability or {}
    g = g.sort_values(["date", "tip", "game_id"]).reset_index(drop=True)
    gc = g[g["completed"]].copy()
    for side in ("home", "away"):
        g[f"{side}_pts_"] = g[f"{side}_pts"]
    pr, rate_state = pregame_rates(gc, p, cfg.player_half_life_days)
    beta = fit_box_prior(gc, pr, box_until)
    rc = [f"r_{c}" for c in RATE_STATS]
    pr["box_v"] = pr[rc].to_numpy() @ beta
    played = pr["min"] > 0
    center = float(np.average(pr.loc[played, "box_v"], weights=pr.loc[played, "min"]))
    pr["box_v"] -= center
    b_off, b_def = fit_box_prior_od(gc, pr, box_until)
    for col, bb in (("box_o", b_off), ("box_d", b_def)):
        pr[col] = pr[rc].to_numpy() @ bb
        pr[col] -= float(np.average(pr.loc[played, col], weights=pr.loc[played, "min"]))
    if verbose:
        print("box prior beta (per-36 -> net/100):", dict(zip(RATE_STATS, np.round(beta, 3))))

    # four factors per completed game, per side (offense of that side)
    ffh, ffa = _ff(gc, "home"), _ff(gc, "away")
    ffh.index = ffa.index = gc["game_id"].to_numpy()

    teams = sorted(ARENAS)
    elo = Elo()
    last_game = {}                 # team -> (date, lat, lon)
    recent_dates = defaultdict(list)
    ff_off = {t: None for t in teams}
    ff_def = {t: None for t in teams}
    lg_ff = None
    proj_min: dict = {}            # pid -> EW minutes when playing
    last_team: dict = {}           # pid -> (team, date)
    latest_box_v: dict = {}        # pid -> latest pregame box value
    latest_od: dict = {}           # pid -> (offense value, defense value) from box prior
    values: dict = {}              # pid -> current player value (APM shrunk to box)
    lineup_norm: dict = {}         # team -> EW lineup strength
    team_season = {}
    last_apm = None
    ratings = None
    lineup_by_game: dict = {}
    pr_by_game = {k: v for k, v in pr.groupby("game_id")}

    rows = []
    for d, day in g.groupby("date", sort=True):
        # ---------- refit ratings for this date ----------
        ratings = fit_team_ratings(gc, d, teams, cfg.half_life_days, cfg.ridge_alpha,
                                   lineups=lineup_by_game if cfg.lineup_adjusted else None,
                                   league_half_life=cfg.league_half_life_days) or ratings
        if last_apm is None or (d - last_apm).days >= 7:
            if len(latest_box_v) > 50:
                values = fit_apm(gc, p, d, latest_box_v, cfg.player_half_life_days, cfg.player_alpha)
                last_apm = d

        for gm in day.itertuples(index=False):
            season = gm.season
            f = {"game_id": gm.game_id}
            # ----- lineups -----
            lu = {}
            for side, team in (("home", gm.home), ("away", gm.away)):
                if known_lineups and gm.completed and gm.game_id in pr_by_game:
                    x = pr_by_game[gm.game_id]
                    av = x.loc[(x["team"] == team) & (x["min"] > 0), "pid"].astype("int64").tolist()
                elif gm.game_id in availability and team in availability[gm.game_id]:
                    av = list(availability[gm.game_id][team])
                else:
                    av = [q for q, (tm, dt) in last_team.items() if tm == team and (d - dt).days <= 21]
                L, Lo, Ld, top = _lineup(av, proj_min, values, latest_box_v, latest_od)
                lu[side] = L
                f[f"{side}_lineup"] = L
                f[f"{side}_lineup_delta"] = L - lineup_norm.get(team, (L, Lo, Ld))[0]
                f[f"{side}_lineup_off"] = Lo
                f[f"{side}_lineup_def"] = Ld
                f[f"{side}_lineup_off_delta"] = Lo - lineup_norm.get(team, (L, Lo, Ld))[1]
                f[f"{side}_lineup_def_delta"] = Ld - lineup_norm.get(team, (L, Lo, Ld))[2]
                f[f"{side}_top_value"] = top
            # ----- team ratings -----
            if ratings is not None:
                for side, team in (("home", gm.home), ("away", gm.away)):
                    i = ratings.idx(team)
                    f[f"{side}_off"] = ratings.off[i]
                    f[f"{side}_def"] = ratings.deff[i]
                    f[f"{side}_pace"] = ratings.pace[i]
                    f[f"{side}_neff"] = ratings.n_eff[i]
                f["lg_ppp"], f["lg_pace"], f["hca"] = ratings.lg_ppp, ratings.lg_pace, ratings.hca
                f["lu_k"] = ratings.lu_k
            # ----- elo -----
            ed, ep = elo.prob(gm.home, gm.away, season, gm.neutral)
            f["elo_diff"], f["elo_p"] = ed, ep
            # ----- rest / travel / schedule -----
            for side, team in (("home", gm.home), ("away", gm.away)):
                lg_ = last_game.get(team)
                rest = (d - lg_[0]).days if lg_ else 7
                f[f"{side}_rest"] = min(rest, 7)
                f[f"{side}_b2b"] = float(rest == 1)
                f[f"{side}_g7"] = sum(1 for x in recent_dates[team] if 0 < (d - x).days <= 7)
                f[f"{side}_travel"] = haversine((lg_[1], lg_[2]), (gm.loc_lat, gm.loc_lon)) if lg_ else 0.0
                f[f"{side}_tz"] = (gm.loc_lon - lg_[2]) / 15.0 if lg_ else 0.0
                f[f"{side}_gp"] = team_season.get((team, season), 0)
                for k in FF:
                    f[f"{side}_o_{k}"] = ff_off[team][k] if ff_off[team] is not None else np.nan
                    f[f"{side}_d_{k}"] = ff_def[team][k] if ff_def[team] is not None else np.nan
            f["altitude"] = gm.alt
            f["playoffs"] = float(gm.stype == 3)
            f["month"] = gm.date.month
            rows.append(f)
            lineup_by_game[gm.game_id] = (lu["home"], lu["away"])

        # ---------- update state with this date's results ----------
        done = day[day["completed"]]
        for gm in done.itertuples(index=False):
            elo.update(gm.home, gm.away, gm.season, gm.neutral, gm.margin)
            for team in (gm.home, gm.away):
                last_game[team] = (d, gm.loc_lat, gm.loc_lon)
                recent_dates[team] = [x for x in recent_dates[team] if (d - x).days < 10] + [d]
                team_season[(team, gm.season)] = team_season.get((team, gm.season), 0) + 1
            h, a = ffh.loc[gm.game_id], ffa.loc[gm.game_id]
            for team, o, dd in ((gm.home, h, a), (gm.away, a, h)):
                for store, val in ((ff_off, o), (ff_def, dd)):
                    cur = store[team]
                    store[team] = val.copy() if cur is None else 0.9 * cur + 0.1 * val
            if gm.game_id in pr_by_game:
                x = pr_by_game[gm.game_id]
                for r in x.itertuples(index=False):
                    pid = int(r.pid)
                    latest_box_v[pid] = r.box_v
                    latest_od[pid] = (r.box_o, r.box_d)
                    if r.min > 0:
                        proj_min[pid] = r.min if pid not in proj_min else 0.75 * proj_min[pid] + 0.25 * r.min
                        last_team[pid] = (r.team, d)
            rw = [r_ for r_ in rows[-len(day):] if r_["game_id"] == gm.game_id][0]
            for side, team in (("home", gm.home), ("away", gm.away)):
                cur = np.array([rw[f"{side}_lineup"], rw[f"{side}_lineup_off"], rw[f"{side}_lineup_def"]])
                lineup_norm[team] = tuple(cur if team not in lineup_norm else 0.85 * np.array(lineup_norm[team]) + 0.15 * cur)
        # new season: pull four factors halfway back to league average
        if len(done) and lg_ff is None:
            lg_ff = pd.concat([ffh, ffa]).mean()

    feats = pd.DataFrame(rows)
    state = dict(proj_min=proj_min, last_team=last_team, values=values, latest_box_v=latest_box_v, latest_od=latest_od,
                 lineup_norm=lineup_norm, beta=beta, center=center, rate_state=rate_state)
    return feats, state


def _lineup(av, proj_min, values, box_v, od, cap=40.0):
    if not av:
        return 0.0, 0.0, 0.0, 0.0
    m = np.array([proj_min.get(q, 10.0) for q in av], float)
    m = np.minimum(m, cap)
    # only the top 10 projected players share the 240 minutes
    order = np.argsort(-m)
    keep = order[:10]
    mm = np.zeros_like(m)
    mm[keep] = m[keep]
    for _ in range(3):
        s = mm.sum()
        if s <= 0:
            break
        mm = np.minimum(mm * 240.0 / s, cap)
    v = np.array([values.get(q, box_v.get(q, -2.0)) for q in av], float)
    L = float(np.sum(mm / 48.0 * v))
    o = np.array([od.get(q, (-1.0, 1.0))[0] for q in av], float)
    dfn = np.array([od.get(q, (-1.0, 1.0))[1] for q in av], float)
    top = float(np.max(v[keep])) if len(keep) else 0.0
    return L, float(np.sum(mm / 48.0 * o)), float(np.sum(mm / 48.0 * dfn)), top
