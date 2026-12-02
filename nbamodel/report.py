"""HTML pages: backtest report (docs/backtest.html) and daily picks dashboard (docs/index.html).
Self-contained (no external scripts), light/dark aware, readable on a phone."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from .backtest import bootstrap_roi, calibration_table
from .config import DOCS

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f5f5f4;--text-primary:#191919;--text-secondary:#666666;
--grid:#e4e4e4;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#6a4ce2;--good:#008a17;--bad:#d93b3c}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
--surface-2:#242424;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;--series-1:#338ced;--series-2:#e76624;
--series-3:#00a888;--series-4:#9887ef;--good:#0aac23;--bad:#eb6263}}
body{margin:0;background:var(--surface-1);color:var(--text-primary);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:1060px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:24px;margin:8px 0 4px}h2{font-size:18px;margin:32px 0 8px}h3{font-size:15px;margin:18px 0 6px}
.sub{color:var(--text-secondary);margin:0 0 16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}
.tile{background:var(--surface-2);border-radius:10px;padding:12px 14px}.tile .k{color:var(--text-secondary);font-size:12px}
.tile .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.tile .n{font-size:12px;color:var(--text-secondary)}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:600}
.pos{color:var(--good)}.neg{color:var(--bad)}.note{color:var(--text-secondary);font-size:13px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:4px 0}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
svg text{fill:var(--text-secondary);font-size:11px}.tag{display:inline-block;padding:1px 7px;border-radius:9px;background:var(--surface-2);font-size:12px}
"""


def _page(title, body):
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title><style>{CSS}</style>"
            f"</head><body class='viz-root'><main>{body}</main></body></html>")


def _fmt(v, d=1, pct=False, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if pct:
        return f"{v * 100:+.1f}%" if sign else f"{v * 100:.1f}%"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _cls(v):
    return "pos" if v > 0 else ("neg" if v < 0 else "")


def _line_chart(series: dict, title_y="Units", w=1000, h=260):
    """series: name -> list of (index, value). Cumulative lines; one y axis; zero baseline."""
    colors = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"]
    allv = [v for s in series.values() for _, v in s] or [0]
    maxx = max((len(s) for s in series.values()), default=1)
    lo, hi = min(min(allv), 0), max(max(allv), 0)
    pad = (hi - lo) * 0.08 or 1
    lo, hi = lo - pad, hi + pad
    L, R, T, B = 46, 12, 10, 26
    X = lambda i: L + (w - L - R) * i / max(maxx - 1, 1)  # noqa: E731
    Y = lambda v: T + (h - T - B) * (hi - v) / (hi - lo)  # noqa: E731
    out = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='{html.escape(title_y)}'>"]
    for t in np.linspace(lo, hi, 5):
        out.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='var(--grid)' stroke-width='1'/>"
                   f"<text x='{L - 6}' y='{Y(t) + 4:.1f}' text-anchor='end'>{t:+.0f}</text>")
    out.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(0):.1f}' y2='{Y(0):.1f}' stroke='var(--text-secondary)' stroke-width='1'/>")
    out.append(f"<text x='{w - R}' y='{h - 6}' text-anchor='end'>bets in date order →</text>")
    legend = []
    for k, (name, s) in enumerate(series.items()):
        if not s:
            continue
        c = colors[k % 4]
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in s)
        out.append(f"<polyline points='{pts}' fill='none' stroke='{c}' stroke-width='2' stroke-linejoin='round'>"
                   f"<title>{html.escape(name)}: {s[-1][1]:+.1f}u after {len(s)} bets</title></polyline>")
        i, v = s[-1]
        out.append(f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='4' fill='{c}' stroke='var(--surface-1)' stroke-width='2'>"
                   f"<title>{html.escape(name)}: {v:+.1f}u</title></circle>")
        legend.append(f"<span><i style='background:{c}'></i>{html.escape(name)} ({v:+.1f}u)</span>")
    out.append("</svg>")
    return f"<div class='legend'>{''.join(legend)}</div>" + "".join(out)


def _calib_chart(ct: pd.DataFrame, w=420, h=300):
    L, R, T, B = 40, 12, 10, 30
    X = lambda v: L + (w - L - R) * v  # noqa: E731
    Y = lambda v: T + (h - T - B) * (1 - v)  # noqa: E731
    o = [f"<svg viewBox='0 0 {w} {h}' width='100%' style='max-width:{w}px' role='img' aria-label='calibration'>"]
    for t in (0, .25, .5, .75, 1):
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(t)}' y2='{Y(t)}' stroke='var(--grid)'/>"
                 f"<text x='{L - 6}' y='{Y(t) + 4}' text-anchor='end'>{t:.0%}</text>"
                 f"<text x='{X(t)}' y='{h - 10}' text-anchor='middle'>{t:.0%}</text>")
    o.append(f"<line x1='{X(0)}' y1='{Y(0)}' x2='{X(1)}' y2='{Y(1)}' stroke='var(--text-secondary)' stroke-dasharray='4 4'/>")
    for r in ct.itertuples():
        rad = 4 + 6 * np.sqrt(r.games / ct["games"].max())
        o.append(f"<circle cx='{X(r.predicted):.1f}' cy='{Y(r.actual):.1f}' r='{rad:.1f}' fill='var(--series-1)' "
                 f"stroke='var(--surface-1)' stroke-width='2'><title>predicted {r.predicted:.1%} · actual "
                 f"{r.actual:.1%} · {r.games} games</title></circle>")
    o.append("</svg>")
    return "".join(o)


def write_backtest(ev: pd.DataFrame, dk: pd.DataFrame, summ: list, seasons: list):
    DOCS.mkdir(exist_ok=True)
    comb = [s for s in summ if s["label"].startswith("Backtest")][0]
    b = ev[ev["season"].isin(seasons)].sort_values(["date", "game_id"])
    bt_only = b[b["season"].isin(seasons[:2])]
    body = ["<h1>NBA projection model — walk-forward backtest</h1>",
            "<p class='sub'>Every prediction uses only data available before that game. Model retrains every 14 days. "
            "2023-24 and 2024-25 are the backtest; 2025-26 and 2026-27 so far are a holdout nobody tuned on. "
            "Benchmarks are consensus closing lines (The Odds API, 9–18 books).</p>"]
    t = comb
    body.append("<div class='tiles'>"
                f"<div class='tile'><div class='k'>Margin error (MAE)</div><div class='v'>{t['margin_mae_model']:.2f}</div>"
                f"<div class='n'>closing line {t['margin_mae_market']:.2f}</div></div>"
                f"<div class='tile'><div class='k'>Game total error</div><div class='v'>{t['total_mae_model']:.2f}</div>"
                f"<div class='n'>closing line {t['total_mae_market']:.2f}</div></div>"
                f"<div class='tile'><div class='k'>Team total error</div><div class='v'>{t['team_total_mae_model']:.2f}</div>"
                f"<div class='n'>implied by close {t['team_total_mae_market']:.2f}</div></div>"
                f"<div class='tile'><div class='k'>Winner picked</div><div class='v'>{t['winner_acc_model']:.1%}</div>"
                f"<div class='n'>closing favorite {t['winner_acc_market']:.1%}</div></div></div>"
                "<p class='note'>2023-24 + 2024-25 combined, points. Lower error is better.</p>")

    # accuracy table
    rows = "".join(
        f"<tr><td>{s['label']}</td><td>{s['games']}</td><td>{s['margin_mae_model']:.2f}</td><td>{s['margin_mae_market']:.2f}</td>"
        f"<td>{s['total_mae_model']:.2f}</td><td>{s['total_mae_market']:.2f}</td><td>{s['team_total_mae_model']:.2f}</td>"
        f"<td>{s['team_total_mae_market']:.2f}</td><td>{s['winner_acc_model']:.1%}</td><td>{s['logloss_model']:.3f}</td>"
        f"<td>{s['logloss_market']:.3f}</td></tr>" for s in summ)
    body.append("<h2>Projection accuracy vs the closing line</h2><div class='wrap'><table><tr><th>Season</th><th>Games</th>"
                "<th>Margin MAE</th><th>Close</th><th>Total MAE</th><th>Close</th><th>Team tot MAE</th><th>Close</th>"
                "<th>Winner %</th><th>ML log loss</th><th>Close</th></tr>" + rows + "</table></div>")

    # betting results
    body.append("<h2>Betting results by edge threshold</h2><p class='note'>Spread and total bets graded at the consensus "
                "closing line at -110 (break-even 52.4%). Moneyline prices are <b>synthetic</b> for these seasons "
                "(closing spread converted to a win probability plus 4.5% vig) because free closing moneylines don't "
                "exist for them. Units = 1 unit risked per bet. 95% interval from bootstrap.</p>")
    for s in summ:
        trs = []
        for k, v in s["bets"].items():
            mk = k.split(">=")[0]
            if v["n"] == 0:
                continue
            col = f"{mk}_profit"
            sub = ev[ev["season"].isin(_seasons_for(s["label"], seasons))]
            sub = sub[sub[f"{mk}_edge"] >= float(k.split(">=")[1].strip().rstrip('%')) / 100]
            lo, hi = bootstrap_roi(sub[col])
            trs.append(f"<tr><td>{mk.upper()} edge ≥ {k.split('>=')[1].strip()}</td><td>{v['n']}</td><td>{v['record']}</td>"
                       f"<td>{_fmt(v['win%'], pct=True)}</td><td class='{_cls(v['units'])}'>{v['units']:+.1f}</td>"
                       f"<td class='{_cls(v['roi'])}'>{_fmt(v['roi'], pct=True, sign=True)}</td>"
                       f"<td>{_fmt(lo, pct=True, sign=True)} to {_fmt(hi, pct=True, sign=True)}</td></tr>")
        body.append(f"<h3>{s['label']}</h3><div class='wrap'><table><tr><th>Bet</th><th>Bets</th><th>W-L-P</th>"
                    f"<th>Win %</th><th>Units</th><th>ROI</th><th>95% ROI range</th></tr>{''.join(trs)}</table></div>")

    # cumulative units chart: 3%+ edge, by market, backtest seasons
    for mk, name in (("spread", "Spread"), ("total", "Total")):
        ser = {}
        for s in seasons:
            x = b[(b["season"] == s) & (b[f"{mk}_edge"] >= 0.03)]
            if len(x):
                ser[f"{s - 1}-{str(s)[2:]}"] = list(enumerate(x[f"{mk}_profit"].cumsum().round(2)))
        body.append(f"<h3>{name} bets with 3%+ edge — cumulative units</h3>" + _line_chart(ser))

    ct = calibration_table(bt_only)
    body.append("<h2>Is the win probability honest?</h2><p class='note'>Games grouped by the model's home win "
                "probability. Dots on the dashed line = well calibrated. Dot size = number of games.</p>"
                + _calib_chart(ct) + "<div class='wrap'><table><tr><th>Predicted range</th><th>Games</th>"
                "<th>Predicted</th><th>Actual</th></tr>" + "".join(
                    f"<tr><td>{r.bin}</td><td>{r.games}</td><td>{r.predicted:.1%}</td><td>{r.actual:.1%}</td></tr>"
                    for r in ct.itertuples()) + "</table></div>")

    if len(dk):
        body.append("<h2>Betting DraftKings opening lines (2025-26 on)</h2><p class='note'>ESPN archives DraftKings "
                    "opening and closing lines from 2025-26. Spreads and totals are bet at the <b>opening</b> line "
                    "(graded at -110); moneylines at the actual closing price. Openers are posted before injury news, "
                    "so this run does <b>not</b> let the model see who actually played: lineups come only from each "
                    "team's recent games. CLV = points the line moved toward the model's side between open and close; "
                    "steady positive CLV is the best early sign that an edge is real.</p>")
        trs = []
        for mk in ("spread", "total", "ml"):
            for thr in (0.0, 0.03, 0.05, 0.08):
                x = dk[dk[f"dk_{mk}_edge"] >= thr]
                if not len(x):
                    continue
                clv = f"{x[f'dk_{mk}_clv'].mean():+.2f}" if mk != "ml" else "–"
                wins = int((x[f"dk_{mk}_profit"] > 0).sum())
                losses = int((x[f"dk_{mk}_profit"] < 0).sum())
                trs.append(f"<tr><td>{mk.upper()} edge ≥ {thr:.0%}</td><td>{len(x)}</td><td>{wins}-{losses}</td>"
                           f"<td class='{_cls(x[f'dk_{mk}_profit'].sum())}'>{x[f'dk_{mk}_profit'].sum():+.1f}</td>"
                           f"<td>{x[f'dk_{mk}_profit'].mean():+.1%}</td><td>{clv}</td></tr>")
        body.append("<div class='wrap'><table><tr><th>Bet</th><th>Bets</th><th>W-L</th><th>Units</th><th>ROI</th>"
                    "<th>Avg CLV (pts)</th></tr>" + "".join(trs) + "</table></div>")
    (DOCS / "backtest.html").write_text(_page("NBA model backtest", "".join(body)))


def _seasons_for(label, seasons):
    if label.startswith("Backtest"):
        return seasons[:2]
    y = int(label[:4]) + 1
    return [y]


def write_dashboard(day, picks: pd.DataFrame, record: pd.DataFrame, injuries: pd.DataFrame, calib: dict):
    DOCS.mkdir(exist_ok=True)
    body = [f"<h1>NBA projections — {pd.Timestamp(day):%a %b %d, %Y}</h1>",
            "<p class='sub'>Projected scores from the model; lines are DraftKings at the time of the run. "
            "Edge = model probability minus the break-even probability of the price. "
            "<a href='backtest.html'>Backtest report</a> · <a href='market.html'>Line movement &amp; sharp money</a></p>"]
    if not len(picks):
        body.append("<p>No games today.</p>")
    else:
        trs = []
        for r in picks.itertuples():
            def bet(side, edge, flag):
                if not isinstance(side, str) or not side:
                    return "–"
                s = html.escape(side)
                return f"<b>{s}</b> <span class='tag'>{edge:+.1%}</span>" if flag else f"{s} <span class='note'>{edge:+.1%}</span>"
            trs.append(
                f"<tr><td>{r.away} @ {r.home}<div class='note'>{r.tip_local}</div></td>"
                f"<td>{r.proj_away:.1f}–{r.proj_home:.1f}</td><td>{r.proj_total:.1f}</td>"
                f"<td>{r.home if r.p_home_win >= .5 else r.away} {max(r.p_home_win, 1 - r.p_home_win):.0%}</td>"
                f"<td>{_fmt(-r.proj_margin, 1, sign=True)}</td>"
                f"<td>{_fmt(r.spread_home, 1, sign=True)}</td><td>{bet(r.spread_pick, r.spread_edge, r.spread_flag)}</td>"
                f"<td>{_fmt(r.total_line, 1)}</td><td>{bet(r.total_pick, r.total_edge, r.total_flag)}</td>"
                f"<td>{bet(r.ml_pick, r.ml_edge, r.ml_flag)}</td>"
                f"<td>{r.out_home} / {r.out_away}</td></tr>")
        body.append("<div class='wrap'><table><tr><th>Game</th><th>Proj score (away–home)</th><th>Total</th>"
                    "<th>Winner</th><th>Model line (home)</th><th>DK line</th><th>Spread pick</th><th>DK total</th>"
                    "<th>Total pick</th><th>ML pick</th><th>Out (home/away)</th></tr>" + "".join(trs) +
                    "</table></div><p class='note'>Bold picks cleared the edge threshold. Team totals are in the "
                    "CSV (picks_today.csv).</p>")
    if len(record):
        body.append("<h2>Live record (flagged picks)</h2><div class='wrap'><table><tr><th>Market</th><th>Bets</th>"
                    "<th>W-L-P</th><th>Units</th><th>ROI</th></tr>" + "".join(
                        f"<tr><td>{r.market}</td><td>{r.bets}</td><td>{r.record}</td><td class='{_cls(r.units)}'>"
                        f"{r.units:+.1f}</td><td>{r.roi:+.1%}</td></tr>" for r in record.itertuples()) + "</table></div>")
    if len(injuries):
        body.append("<h3>Players ruled out</h3><p class='note'>" + html.escape(
            "; ".join(f"{r.team}: {r.name}" for r in injuries.itertuples())) + "</p>")
    body.append(f"<p class='note'>Score SDs: margin {calib.get('sd_margin', 0):.1f}, total {calib.get('sd_total', 0):.1f}.</p>")
    (DOCS / "index.html").write_text(_page("NBA projections", "".join(body)))


# ------------------------------------------------------------------ market tracker page
def _spark(vals, w=150, h=34):
    v = [x for x in vals if x == x]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    rng = (hi - lo) or 1.0
    pts = " ".join(f"{2 + (w - 4) * i / (len(v) - 1):.1f},{h - 3 - (h - 6) * (x - lo) / rng:.1f}" for i, x in enumerate(v))
    return (f"<svg viewBox='0 0 {w} {h}' width='{w}' height='{h}' role='img' aria-label='line history'>"
            f"<polyline points='{pts}' fill='none' stroke='var(--series-1)' stroke-width='2' stroke-linejoin='round'/>"
            f"<circle cx='{w - 2:.1f}' cy='{h - 3 - (h - 6) * (v[-1] - lo) / rng:.1f}' r='3' fill='var(--series-1)'/></svg>")


def _bar(handle, bets):
    def one(lbl, v, var):
        if v != v:
            return f"<div class='note'>{lbl}: –</div>"
        return (f"<div class='br'><span class='bl'>{lbl}</span><span class='bt'><i style='width:{v:.0f}%;"
                f"background:var({var})'></i></span><span class='bv'>{v:.0f}%</span></div>")
    return one("Money", handle, "--series-1") + one("Bets", bets, "--series-2")


MARKET_CSS = """
.card{background:var(--surface-2);border-radius:12px;padding:12px 14px;margin:12px 0}
.card h3{margin:0 0 2px}.mk{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px;margin-top:8px}
.mkt{border-top:1px solid var(--grid);padding-top:8px}.sides{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.br{display:flex;align-items:center;gap:6px;font-size:12px;margin:2px 0}.bl{width:40px;color:var(--text-secondary)}
.bt{flex:1;height:8px;background:var(--grid);border-radius:4px;overflow:hidden}.bt i{display:block;height:100%;border-radius:4px}
.bv{width:34px;text-align:right;font-variant-numeric:tabular-nums}
.flag{display:inline-block;padding:2px 8px;border-radius:9px;font-size:12px;font-weight:600;background:var(--series-1);color:#fff}
.flag.strong{background:var(--bad)}.why{font-size:12px;color:var(--text-secondary);margin:2px 0 0}
"""


def _line_txt(mk, side, r, g):
    if mk == "spread":
        ln = r["line_now"]
        if ln != ln:
            return "–"
        team = g["home"] if side == "home" else g["away"]
        v = ln if side == "home" else -ln
        return f"{team} {v:+g}"
    if mk == "total":
        return f"{side.title()} {r['line_now']:g}" if r["line_now"] == r["line_now"] else "–"
    team = g["home"] if side == "home" else g["away"]
    return f"{team} {r['price_now']:+.0f}" if r["price_now"] == r["price_now"] else team


def write_market(ts, upcoming: pd.DataFrame, hist: pd.DataFrame, scores: pd.DataFrame, flags: pd.DataFrame, src: str):
    DOCS.mkdir(exist_ok=True)
    body = [f"<h1>NBA line movement &amp; sharp money</h1><p class='sub'>Updated {ts:%a %b %d, %-I:%M %p} ET · "
            f"lines: DraftKings via ESPN · splits: {html.escape(src)} · refreshes about every 15 minutes. "
            "<a href='index.html'>Model projections</a></p>"]
    flagged = scores[scores["score"] >= 4].sort_values("score", ascending=False) if len(scores) else scores
    body.append("<div class='tiles'>"
                f"<div class='tile'><div class='k'>Games tracked</div><div class='v'>{len(upcoming)}</div></div>"
                f"<div class='tile'><div class='k'>Sharp flags now</div><div class='v'>{len(flagged)}</div>"
                f"<div class='n'>score 4+ (6+ strong)</div></div></div>")
    if len(flagged):
        trs = []
        for r in flagged.itertuples():
            g = {"home": r.home, "away": r.away}
            strong = "strong" if r.score >= 6 else ""
            trs.append(f"<tr><td>{r.away} @ {r.home}</td><td>{r.market.upper()}</td><td><b>"
                       f"{html.escape(_line_txt(r.market, r.side, r._asdict(), g))}</b></td>"
                       f"<td><span class='flag {strong}'>{r.score:.0f}</span></td>"
                       f"<td style='text-align:left;white-space:normal'>{html.escape(r.reasons)}</td></tr>")
        body.append("<h2>Flagged sides</h2><div class='wrap'><table><tr><th>Game</th><th>Market</th><th>Side</th>"
                    "<th>Score</th><th style='text-align:left'>Why</th></tr>" + "".join(trs) + "</table></div>")
    # per-game cards
    if len(scores):
        for gid, sg in scores.groupby("game_id", sort=False):
            g = sg.iloc[0]
            tip = pd.to_datetime(g["tip"])
            h = hist[hist["game_id"] == gid] if len(hist) else hist
            blocks = []
            for mk in ("spread", "total", "ml"):
                sm = sg[sg["market"] == mk]
                if not len(sm):
                    continue
                from .market import market_series
                ser = market_series(h, mk) if len(h) else pd.DataFrame()
                sides = []
                for r in sm.itertuples():
                    rd = r._asdict()
                    tag = (f" <span class='flag {'strong' if r.score >= 6 else ''}'>{r.score:.0f}</span>"
                           if r.score >= 4 else "")
                    sides.append(f"<div><div><b>{html.escape(_line_txt(mk, r.side, rd, g))}</b>{tag}</div>"
                                 f"{_bar(r.handle, r.bets)}"
                                 + (f"<div class='why'>{html.escape(r.reasons)}</div>" if r.reasons else "") + "</div>")
                a = sm.iloc[0]
                if mk == "ml":
                    mv = f"home win prob {a['open_eff']:.0%} → {a['eff_now']:.0%}"
                elif mk == "spread":
                    mv = f"{g['home']} {(-a['open_eff']):+.1f} → {a['line_now']:+g} (open → now)"
                else:
                    mv = f"{a['open_eff']:.1f} → {a['line_now']:g} (open → now)"
                blocks.append(f"<div class='mkt'><div style='display:flex;justify-content:space-between;gap:8px;"
                              f"align-items:center'><b>{ {'spread': 'Spread', 'total': 'Total', 'ml': 'Moneyline'}[mk] }</b>"
                              f"{_spark(list(ser['eff']) if len(ser) else [])}</div><div class='note'>{html.escape(mv)}"
                              f" · {int(a['snaps'])} snapshots</div><div class='sides'>{''.join(sides)}</div></div>")
            body.append(f"<div class='card'><h3>{g['away']} @ {g['home']}</h3><div class='note'>{tip:%a %-I:%M %p} ET"
                        f"</div><div class='mk'>{''.join(blocks)}</div></div>")
    elif not len(upcoming):
        body.append("<p>No upcoming games right now.</p>")
    # flag track record
    if len(flags) and "result" in flags:
        done = flags[flags["result"].notna()]
        if len(done):
            trs = []
            for (mk, lab), x in [((m, f"{m.upper()} score {lo}+"), flags[(flags['market'] == m) & (flags['max_score'] >= lo)
                                                                         & flags['result'].notna()])
                                 for m in ("spread", "total", "ml") for lo in (4, 6)]:
                if not len(x):
                    continue
                w, l_, p = int((x["result"] > 0).sum()), int((x["result"] < 0).sum()), int((x["result"] == 0).sum())
                trs.append(f"<tr><td>{lab}</td><td>{len(x)}</td><td>{w}-{l_}-{p}</td>"
                           f"<td class='{_cls(x['profit'].sum())}'>{x['profit'].sum():+.1f}</td>"
                           f"<td>{x['clv'].mean():+.2f}</td></tr>")
            body.append("<h2>Flag track record</h2><p class='note'>Graded at the line when the flag first fired. "
                        "CLV = how far the line kept moving the flag's way afterward (points; moneyline in win-prob "
                        "points). Positive CLV over a few hundred flags is the real test.</p><div class='wrap'><table>"
                        "<tr><th>Flags</th><th>Bets</th><th>W-L-P</th><th>Units</th><th>Avg CLV</th></tr>"
                        + "".join(trs) + "</table></div>")
    page = _page("NBA line movement", "".join(body)).replace("</style>", MARKET_CSS + "</style>")
    (DOCS / "market.html").write_text(page)
