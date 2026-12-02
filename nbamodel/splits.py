"""DraftKings betting splits (% of handle and % of bets) for every NBA game.

Primary source: DraftKings Network splits page (server-rendered HTML, NBA event group 42648).
Fallback: VSiN's DraftKings splits page (same DraftKings data, no odds).
Both parsers work on the page's visible text, so a cosmetic redesign doesn't break them; the raw HTML of the
latest fetch is saved to data/market/debug/ so a real layout change can be fixed quickly.
"""
from __future__ import annotations

import re
import time

import pandas as pd
import requests

from .config import DATA

DKN = "https://dknetwork.draftkings.com/draftkings-sportsbook-betting-splits/"
VSIN = "https://data.vsin.com/nba/betting-splits/"
DEBUG = DATA / "market" / "debug"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/131.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}

NICK = {"Hawks": "ATL", "Celtics": "BOS", "Nets": "BKN", "Hornets": "CHA", "Bulls": "CHI", "Cavaliers": "CLE",
        "Mavericks": "DAL", "Nuggets": "DEN", "Pistons": "DET", "Warriors": "GS", "Rockets": "HOU", "Pacers": "IND",
        "Clippers": "LAC", "Lakers": "LAL", "Grizzlies": "MEM", "Heat": "MIA", "Bucks": "MIL", "Timberwolves": "MIN",
        "Pelicans": "NO", "Knicks": "NY", "Thunder": "OKC", "Magic": "ORL", "76ers": "PHI", "Suns": "PHX",
        "Trail Blazers": "POR", "Blazers": "POR", "Kings": "SAC", "Spurs": "SA", "Raptors": "TOR", "Jazz": "UTAH",
        "Wizards": "WSH"}
NICK_RE = re.compile("|".join(sorted(map(re.escape, NICK), key=len, reverse=True)))
ODDS_RE = re.compile(r"^[+-]\d{3,4}$|^EVEN$", re.I)
PCT_RE = re.compile(r"^(\d{1,3})%$")
MARKETS = {"moneyline": "ml", "spread": "spread", "total": "total"}


def team_of(text: str) -> str | None:
    m = NICK_RE.search(text or "")
    return NICK[m.group(0)] if m else None


def _clean(s: str) -> str:
    return (s.replace("−", "-").replace("–", "-").replace("\xa0", " ").strip())


def _get(url, params=None):
    for i in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 200 and len(r.text) > 2000:
                return r.text
            print(f"  splits fetch {r.status_code} ({len(r.text)} bytes) {url}")
        except requests.RequestException as e:
            print(f"  splits fetch error {e}")
        time.sleep(3 * (i + 1))
    return None


def _tokens(html: str) -> list[str]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    return [x for x in (_clean(s) for s in soup.get_text("\n").split("\n")) if x]


def parse_dkn(html: str) -> pd.DataFrame:
    """Token stream -> rows (away, home, market, selection, line, odds, handle, bets)."""
    toks = _tokens(html)
    rows, game, market, buf = [], None, None, []
    i = 0
    while i < len(toks):
        t = toks[i]
        # game header: "AWAY @ HOME" in one token, or split as "AWAY @" + "HOME" or "AWAY" + "@" + "HOME"
        pair, step = None, 1
        if " @ " in t:
            pair = t.split(" @ ", 1)
        elif t.endswith(" @") and i + 1 < len(toks):
            pair, step = (t[:-2], toks[i + 1]), 2
        elif t == "@" and 0 < i < len(toks) - 1:
            pair, step = (toks[i - 1], toks[i + 1]), 2
        elif t.startswith("@ ") and i > 0:
            pair = (toks[i - 1], t[2:])
        if pair:
            a, h = team_of(pair[0]), team_of(pair[1])
            if a and h and a != h:
                game, market, buf = (a, h), None, []
                i += step
                continue
        low = t.lower()
        if low in MARKETS:
            market, buf = MARKETS[low], []
            i += 1
            continue
        if game and market and ODDS_RE.match(t.replace(" ", "")):
            # expect two percentages next: handle, bets (page column order: Selection, Odds, Handle, Bets)
            pcts = []
            j = i + 1
            while j < len(toks) and len(pcts) < 2 and PCT_RE.match(toks[j]):
                pcts.append(int(PCT_RE.match(toks[j]).group(1)))
                j += 1
            if len(pcts) == 2:
                sel = " ".join(buf[-3:]) if buf else ""
                rows.append({"away": game[0], "home": game[1], "market": market, "selection": sel,
                             "odds": 100.0 if t.upper() == "EVEN" else float(t), "handle": pcts[0], "bets": pcts[1]})
                buf = []
                i = j
                continue
        if game and market:
            buf.append(t)
        i += 1
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    df["selection"] = df["selection"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["line"] = df["selection"].str.extract(r"([+-]?\d+(?:\.\d+)?)\s*$")[0].astype(float)
    df.loc[df["market"] == "ml", "line"] = float("nan")
    df["side"] = df.apply(_side, axis=1)
    return df.dropna(subset=["side"]).drop_duplicates(["away", "home", "market", "side"], keep="first")


def _side(r):
    s = r["selection"].lower()
    if r["market"] == "total":
        return "over" if "over" in s else ("under" if "under" in s else None)
    t = team_of(r["selection"])
    return "home" if t == r["home"] else ("away" if t == r["away"] else None)


def parse_vsin(html: str) -> pd.DataFrame:
    """VSiN rows: 'Away Team Home Team a% h% - o% u% - a% h% ...' in Spread, Total, Money order (handle, bets)."""
    toks = _tokens(html)
    rows = []
    i = 0
    while i < len(toks) - 1:
        a, h = team_of(toks[i]), team_of(toks[i + 1])
        if a and h and a != h:
            pcts = []
            j = i + 2
            while j < len(toks) and len(pcts) < 12:
                m = PCT_RE.match(toks[j])
                if m:
                    pcts.append(int(m.group(1)))
                elif team_of(toks[j]):
                    break
                j += 1
            if len(pcts) == 12:
                # pairs: spread handle (a,h), spread bets, total handle (o,u), total bets, ml handle, ml bets
                for k, mk in enumerate(("spread", "total", "ml")):
                    hp, bp = pcts[4 * k:4 * k + 2], pcts[4 * k + 2:4 * k + 4]
                    sides = ("over", "under") if mk == "total" else ("away", "home")
                    for s, hh, bb in zip(sides, hp, bp):
                        rows.append({"away": a, "home": h, "market": mk, "side": s, "handle": hh, "bets": bb,
                                     "odds": float("nan"), "line": float("nan"), "selection": ""})
                i = j
                continue
        i += 1
    return pd.DataFrame(rows)


def fetch_splits(days=("today", "tomorrow")) -> tuple[pd.DataFrame, str]:
    DEBUG.mkdir(parents=True, exist_ok=True)
    frames = []
    for d in days:
        for page in (1, 2):
            html = _get(DKN, {"tb_eg": "42648", "tb_edate": d, "tb_emt": "0", "tb_page": str(page)})
            if not html:
                break
            if page == 1:
                (DEBUG / f"dkn_{d}.html").write_text(html)
            df = parse_dkn(html)
            if not len(df):
                break
            frames.append(df)
            if "Next" not in html:
                break
    if frames:
        out = pd.concat(frames).drop_duplicates(["away", "home", "market", "side"])
        return out, "draftkings-network"
    html = _get(VSIN)
    if html:
        (DEBUG / "vsin.html").write_text(html)
        df = parse_vsin(html)
        if len(df):
            return df, "vsin"
    return pd.DataFrame(), "none"
