"""Download raw data.

Historical box scores / schedules: sportsdataverse hoopR-nba-data (ESPN data, refreshed daily on GitHub).
Closing lines: hoopR's consensus closing spread & total from The Odds API (keyed by ESPN game id).
Current-season lines + injuries: ESPN directly (see live.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import requests

from .config import HOOPR, RAW

TABLES = {
    "team_box": "team_box/parquet/team_box_{s}.parquet",
    "player_box": "player_box/parquet/player_box_{s}.parquet",
    "schedules": "schedules/parquet/nba_schedule_{s}.parquet",
}
LINES = "betting_lines/closing_lines_odds_api.parquet"


def _get(url: str, dest: Path, tries: int = 4) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return False
            r.raise_for_status()
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return True
        except requests.RequestException as e:
            print(f"  retry {i + 1} {url}: {e}")
            time.sleep(2 * (i + 1))
    return False


def fetch(seasons: list[int], refresh_current: int | None = None, force: bool = False) -> None:
    """Download each table for each season. Past seasons are cached; `refresh_current` is always re-pulled."""
    for s in seasons:
        for name, pat in TABLES.items():
            dest = RAW / name / f"{name}_{s}.parquet"
            if dest.exists() and not force and s != refresh_current:
                continue
            ok = _get(f"{HOOPR}/{pat.format(s=s)}", dest)
            print(f"{'ok ' if ok else 'MISSING'} {name} {s}")
    _get(f"{HOOPR}/{LINES}", RAW / "lines" / "closing_lines_odds_api.parquet")
