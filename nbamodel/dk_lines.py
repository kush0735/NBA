"""Harvest DraftKings open/close lines (spread, total, moneyline) from ESPN game JSONs archived by hoopR-nba-raw.

ESPN only carries DraftKings open+close prices from 2025-26 on, so this gives real moneyline prices and
open->close line movement for the most recent seasons. Cached incrementally in data/raw/dk_lines.parquet.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .config import HOOPR_RAW, RAW
from .live import parse_odds

PATH = RAW / "dk_lines.parquet"


def _one(gid: int):
    try:
        r = requests.get(f"{HOOPR_RAW}/json/raw/{gid}.json", timeout=60)
        if r.status_code != 200:
            return {"game_id": gid, "found": False}
        js = r.json()
    except Exception:  # noqa: BLE001
        return None          # transient: retry next run
    pc = js.get("pickcenter") or []
    dk = [x for x in pc if "draft" in ((x.get("provider") or {}).get("name", "").lower())]
    if not dk:
        return {"game_id": gid, "found": False}
    o = parse_odds(dk[0])
    o.update(game_id=gid, found=True)
    return o


def harvest(game_ids, workers: int = 8) -> pd.DataFrame:
    have = pd.read_parquet(PATH) if PATH.exists() else pd.DataFrame(columns=["game_id"])
    todo = sorted(set(int(x) for x in game_ids) - set(have["game_id"].astype(int)))
    print(f"DK lines: {len(have)} cached, fetching {len(todo)}")
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(_one, todo)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)}")
    out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if rows else have
    out["game_id"] = out["game_id"].astype("int64")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    out.drop_duplicates("game_id", keep="last").to_parquet(PATH, index=False)
    return out
