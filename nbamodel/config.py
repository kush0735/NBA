"""Every tunable number and constant in one place."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "output"
DOCS = ROOT / "docs"

HOOPR = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba"
HOOPR_RAW = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-raw/main/nba"
ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
TIMEZONE = "America/New_York"

# ESPN "season" = the year the season ends (2025 = 2024-25)
FIRST_SEASON = 2017          # 2016-17: one warm-up season for ratings priors
BACKTEST_SEASONS = (2024, 2025)
HOLDOUT_SEASONS = (2026, 2027)

# team abbreviation -> (lat, lon, altitude_ft) of home arena
ARENAS = {
    "ATL": (33.757, -84.396, 1050), "BOS": (42.366, -71.062, 20), "BKN": (40.683, -73.975, 30),
    "CHA": (35.225, -80.839, 750), "CHI": (41.881, -87.674, 600), "CLE": (41.496, -81.688, 650),
    "DAL": (32.790, -96.810, 430), "DEN": (39.749, -105.008, 5280), "DET": (42.341, -83.055, 600),
    "GS": (37.768, -122.388, 10), "HOU": (29.751, -95.362, 50), "IND": (39.764, -86.155, 715),
    "LAC": (33.945, -118.343, 100), "LAL": (34.043, -118.267, 300), "MEM": (35.138, -90.051, 340),
    "MIA": (25.781, -80.188, 10), "MIL": (43.045, -87.917, 620), "MIN": (44.979, -93.276, 830),
    "NO": (29.949, -90.082, 10), "NY": (40.751, -73.993, 30), "OKC": (35.463, -97.515, 1200),
    "ORL": (28.539, -81.384, 100), "PHI": (39.901, -75.172, 40), "PHX": (33.446, -112.071, 1100),
    "POR": (45.532, -122.667, 50), "SAC": (38.580, -121.500, 30), "SA": (29.427, -98.438, 650),
    "TOR": (43.643, -79.379, 250), "UTAH": (40.768, -111.901, 4300), "WSH": (38.898, -77.021, 50),
}
TEAMS = set(ARENAS)
# neutral-site cities -> (lat, lon)
CITIES = {
    "Mexico City": (19.40, -99.10), "Paris": (48.84, 2.38), "London": (51.50, 0.00), "Berlin": (52.51, 13.44),
    "Manchester": (53.49, -2.20), "Las Vegas": (36.10, -115.18), "Abu Dhabi": (24.47, 54.60),
    "Lake Buena Vista": (28.37, -81.56), "Orlando": (28.37, -81.56), "Indianapolis": (39.76, -86.16),
}


@dataclass
class Config:
    # --- team ratings (ridge on per-possession results) ---
    half_life_days: float = 45.0        # recency weighting of past games
    league_half_life_days: float = 20.0  # memory for the league-wide scoring level and pace
    ridge_alpha: float = 6.0            # shrinkage of team ratings
    lineup_adjusted: bool = True        # team ratings net of who played (player layer supplies the lineup)
    # --- player impact ---
    player_half_life_days: float = 240.0
    player_alpha: float = 200.0         # ridge shrinkage of adjusted plus-minus toward box prior
    min_minutes_proj_games: int = 10    # games used for projected minutes
    # --- ML layer ---
    lgb_params: dict = field(default_factory=lambda: dict(
        n_estimators=350, learning_rate=0.02, num_leaves=15, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1))
    ml_blend: float = 0.5               # weight of LightGBM residual correction
    retrain_every_days: int = 14
    # --- distribution ---
    margin_sd: float = 12.5
    total_sd: float = 19.0
    # --- betting ---
    vig_ml_overround: float = 0.045     # used only when no real ML price exists
    spread_juice: int = -110
    min_edge_spread: float = 0.03       # cover prob - break-even required to flag
    min_edge_total: float = 0.03
    min_edge_ml: float = 0.03
    kelly_fraction: float = 0.25
