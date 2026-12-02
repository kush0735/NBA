# NBA Game Projection Model (Python + machine learning)

Projects every NBA game's **team scores** and turns them into **moneyline, spread, game total and team total**
probabilities. Each pick is priced against DraftKings. A walk-forward backtest uses only data that was available before each game.

## How it works

```
raw data ──► point-in-time features ──► score model ──► score distribution ──► bet pricing
```

**1. Data** (all free, refreshed daily)

| What | Source |
|---|---|
| Team & player box scores, schedules 2015-16 → today | ESPN data via [sportsdataverse/hoopR-nba-data](https://github.com/sportsdataverse/hoopR-nba-data) |
| Consensus closing spread & total, 2020-21 → 2025-26 (9–18 books) | The Odds API, archived in hoopR-nba-data |
| DraftKings open + close spread/total/moneyline, 2025-26 → today | ESPN game JSON, archived in hoopR-nba-raw (`nbamodel/dk_lines.py`) |
| Today's games, DraftKings lines, rosters, injury report | ESPN public API (`nbamodel/live.py`) |

**2. Features (`features.py`)** — one forward pass over the schedule. Every number uses only games before that date.
- **Team ratings:** opponent-adjusted offense, defense and pace from a ridge regression on points per 100
  possessions. Recent games count more (45-day half-life). League scoring level uses a 20-day half-life. The ratings are
  **net of who played**, so a team that went 3-7 without its star isn't treated as a bad team once he's back.
- **Player impact layer:** a box-score prior learns how per-36 stats translate into on-court net rating.
  Adjusted plus-minus (ridge, shrunk toward that prior) then refines each player.
  - Lineup strength = Σ projected minutes/48 × player value, split into offense and defense.
  - A player missing → the lineup drops → the projection moves.
- **Context:** rest, back-to-backs, games in last 7 days, travel distance, time-zone shift, altitude, Elo, and rolling four
  factors (eFG%, TOV%, ORB%, FT rate, 3PA rate) on offense and defense.

**3. Score model (`model.py`)** — each game becomes two rows (one per team).
- A **structural projection** (possessions × points per possession from the ratings and lineups) is corrected by:
  - a **ridge** layer on lineup, rest, travel and Elo features
  - a **LightGBM** gradient-boosting layer trained on what the ridge layer gets wrong, blended at 50%
- Retrains every 14 days on every finished game since 2017-18.

**4. Distribution → bets.**
- Margin/total error SDs are learned from earlier out-of-sample misses.
- Win probability comes from a logistic fit of outcomes on projected margin.
- Integer lines handle pushes.
- Edge = model probability − break-even probability of the price.

## Backtest results (`docs/backtest.html`)

Settings were tuned only on 2021-22 and 2022-23. The backtest seasons are **2023-24 and 2024-25**. **2025-26 and 2026-27 so far** are a holdout.

- **Accuracy:**
  - The model is close to the closing line but not better.
  - Margin error is about 0.25 pts worse than the close and game totals about 0.4 worse.
  - Win probabilities are well calibrated.
- **Betting at the closing line:** about −5% ROI in every market, roughly the vig. The model has no edge against closing
  numbers, which is normal; the close is the sharpest number in the market.
- **Betting DraftKings opening lines (2025-26 → now, run without injury hindsight):**
  - **Totals** at 3%+ edge returned roughly +5% to +8%, and the line moved toward the model by about 1.4–2.0 points on average before close.
  - Spreads were about break-even with small positive line movement.
  - Moneylines lost money; don't bet ML off this model.
  - That's about 1,000 games, so treat it as promising rather than proven.

**Practical use:** bet **totals early** (morning numbers) when the edge is 3%+. The live log tracks closing-line value
(`spread_clv`, `total_clv` in `data/picks_log.csv`). If that stays positive for 300+ bets, the edge is real.

## Line movement & sharp-money tracker (`run_market.py`)

Every ~15 minutes from about 8 AM to midnight New York time, `market.yml` takes a snapshot of every game on
today's and tomorrow's slate:
- **Lines:** DraftKings spread, total and moneyline with prices, plus the DraftKings opener (from ESPN).
- **Splits:** DraftKings % of money (handle) and % of bets on each side, from the DraftKings Network splits page.
  VSiN's copy of the same DraftKings splits is the fallback.

Each side is scored for sharp-money signals:

| Signal | Rule | Points |
|---|---|---|
| RLM (reverse line movement) | line moved toward a side getting < 45% of bets (≥ 0.5 pt spread, ≥ 1 pt total, ≥ 2% ML) | 3 |
| Money > bets | % money − % bets ≥ 10 / 20 / 30 (and ≥ 40% of money) | 1 / 2 / 3 |
| Steam | ≥ 1 pt spread, ≥ 1.5 pt total, ≥ 4% ML within 75 minutes | 2 |
| Big move | ≥ 1.5 pt spread, ≥ 3 pt total, ≥ 6% ML from the opener | 1 |
| Model agrees | the projection model picks the same side (only when another signal fired) | 1 |

How moves are measured:
- Price-only moves count: 20 cents of juice is treated as about half a point.

How flags work:
- **Score 4+ is flagged, 6+ is strong.**
- Each flag is logged once, with the line at the moment it fired.
- After the game it's graded at that line, plus how far the line kept moving its way (CLV).
- `docs/market.html` shows every game's line history, money vs bets bars, the flags and their track record.

Optional phone alerts:
- Set the repository variable `SHARP_ALERTS` to `on` (Settings → Secrets and variables → Actions → Variables).
- Every strong flag is then posted as a comment on a "Sharp money alerts" issue.
- GitHub's mobile app notifies you if you watch the repo.

Limits:
- DraftKings % of money is a proxy for bigger bettors, not a direct view of sharp action. DraftKings limits sharp accounts.
- GitHub's scheduler can run 5–20 minutes late at busy times, so short-lived steam can be missed.
- No historical splits archive is free, so these signals are graded forward from now; there's no backtest for them yet.

## Running it

Everything runs automatically on GitHub Actions once the repo is set up:

- `daily.yml` runs at about 10:23 AM and 4:47 PM New York time:
  - projects today's slate and logs picks (lines frozen at first sight)
  - grades finished games, including CLV vs the DraftKings close
  - writes `docs/index.html` (phone dashboard) and `output/picks_today.csv`
- `backtest.yml` runs Mondays (or Actions → Run workflow): re-runs the backtest and writes `docs/backtest.html` and `data/calibration.json`.
- For the phone dashboard, turn on GitHub Pages: Settings → Pages → Deploy from branch → `main` / `/docs`.

By hand:

```bash
pip install -r requirements.txt
python run_backtest.py                  # download data, full walk-forward backtest (~15 min)
python run_daily.py                     # today's projections
python -m tests.test_daily_offline 2026-11-28   # daily pipeline on a past date, no ESPN calls
```

## Files

```
run_daily.py            daily job: slate → features → model → picks → log/grade → dashboard
run_backtest.py         walk-forward backtest + report + calibration
run_market.py           line-movement / splits snapshot, sharp flags, market page
nbamodel/config.py      every tunable number
nbamodel/fetch.py       downloads hoopR parquet files
nbamodel/data.py        clean games / player-game / closing-line tables, possessions
nbamodel/ratings.py     ridge team ratings (lineup-adjusted), Elo
nbamodel/players.py     box-score prior, adjusted plus-minus
nbamodel/features.py    point-in-time feature pass
nbamodel/model.py       ridge + LightGBM score model, probability math
nbamodel/backtest.py    walk-forward loop, grading, CLV, calibration
nbamodel/live.py        ESPN slate, DraftKings lines, rosters, injuries
nbamodel/dk_lines.py    DraftKings open/close archive
nbamodel/splits.py      DraftKings % money / % bets scraper (DK Network, VSiN fallback)
nbamodel/market.py      snapshots, movement signals, sharp score, flag log + grading
nbamodel/report.py      backtest report, daily dashboard, market page (HTML)
```

## Known limits / next upgrades

1. **Stint-level RAPM** from play-by-play instead of game-level plus-minus. This is the biggest likely accuracy gain.
2. **Injury report timing:** the backtest uses who played (vs closes) or recent rosters (vs opens). The archived NBA
   injury-report PDFs would make both exact.
3. **Opening lines before 2025-26** to test the open-line edge on more seasons.
4. **Team-total markets:** they're projected but not priced, because there's no free team-total line archive.
