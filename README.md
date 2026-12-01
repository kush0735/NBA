# NBA Projection Model — Python

Same model as the Google Sheet (team totals, game total, winner, spread, market comparison, 0-10 scores for ML / spread / total),
rebuilt in Python to do what Sheets can't.

## What changed vs the Sheet

| | Google Sheet | Python |
|---|---|---|
| Data | Season averages via IMPORTHTML | Every game's box score + DraftKings open/close line (ESPN JSON) |
| Ratings | Raw season ORtg/DRtg | **Opponent-adjusted** (ridge regression), **recency-weighted**, last season as early-season prior |
| Home court / rest | Fixed guess | **Estimated from data** each day (home edge, back-to-back penalty) |
| Simulation | Fixed variance | 20,000 sims/game, variance **learned from real misses**, real overtime |
| 0-10 scores | Hand-set thresholds | Win-probability edge over the price, after **calibrating model vs market** on past games |
| Validation | None | **Walk-forward backtest** vs closing lines + out-of-sample record by score bucket |
| Results tracker | Manual tab | Auto-graded every morning |
| Running | Open the sheet | **Fully automatic** (GitHub Actions, twice daily) |

## How it runs (nothing manual once set up)

- **Daily, 10:41 AM ET** (`.github/workflows/daily.yml`): top up history → grade yesterday → refit ratings → pull today's slate and
  lines → simulate → write `docs/index.html` (phone dashboard), `docs/picks_today.csv`, and the Google Sheet tabs
  `PY_Picks`, `PY_Results`, `PY_Record`, `PY_Ratings` (your existing tabs are not touched).
- **5:11 PM ET** catch-up run for any game whose lines weren't posted in the morning. Lines are frozen at first sight — never refreshed.
- **Mondays** (`backtest.yml`): re-run the backtest and recalibrate (`data/calibration.json`).

## One-time setup (~15 min)

1. Create a GitHub repo and upload this folder (keep the `.github` folder).
2. **Actions tab → "NBA model - weekly backtest & recalibration" → Run workflow.** First run downloads ~3 seasons (~30-45 min), then
   backtests and calibrates. Read the results in the run log or `data/calibration.json`.
3. **Phone dashboard:** Settings → Pages → Deploy from branch → `main` / `/docs`. Bookmark the URL on your iPhone home screen.
   (Pages on a *private* repo needs GitHub Pro; otherwise make the repo public — it holds no personal data — or use the Sheet only.)
4. **Google Sheet (optional):** Google Cloud console → create a service account → create a JSON key. In the repo:
   Settings → Secrets → Actions → add `GOOGLE_SERVICE_ACCOUNT_JSON` (paste the whole JSON) and `SHEET_ID` (the long ID in the
   sheet's URL). Share the sheet with the service account's email as Editor.

## Running by hand

```bash
pip install -r requirements.txt
python run_backtest.py --tune      # history + backtest + calibration
python run_daily.py                # today's picks
python run_daily.py --date 2026-12-05 --no-sheet
python -m tests.test_offline       # full pipeline on synthetic data, no internet
```

## Files

```
nbamodel/espn.py      data feed (scoreboard, box scores, DraftKings lines) + disk cache
nbamodel/store.py     games.csv history builder, today's slate
nbamodel/ratings.py   possessions, rest/B2B, opponent-adjusted ridge ratings
nbamodel/sim.py       Monte Carlo with overtime
nbamodel/project.py   probabilities -> calibration -> EV -> 0-10 scores
nbamodel/backtest.py  walk-forward backtest, calibration, knob tuning
nbamodel/tracker.py   frozen lines, picks log, auto-grading, record by score
nbamodel/outputs.py   phone dashboard + Google Sheet push
nbamodel/config.py    every tunable number
```

## Reading the scores

Score = how many percentage points the calibrated win probability beats the price's break-even, at 0.75 pts per score point
(7.5% edge = 10). The calibration step decides how much the model is trusted over the market; if the backtest shows the model
adds little beyond the closing line, scores shrink automatically. **Check `PY_Record` / the backtest bucket table before
trusting a score band.** The ML pick is the side with the best value, which can be the underdog; "Winner" is the most likely winner.
