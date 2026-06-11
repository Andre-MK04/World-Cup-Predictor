# World Cup 2026 Match Predictor

Python MVP for predicting men’s international football matches as:

- `team_a_win`
- `draw`
- `team_b_win`

The first result model is a chronological multinomial logistic regression pipeline. The project also includes a Poisson expected-goals layer that estimates team goals, converts those estimates into scoreline probabilities, and compares logistic, Poisson, and ensemble result probabilities.

## Project Structure

```text
worldcup-predictor/
  README.md
  requirements.txt
  data/
    raw/
      historical_results.csv
      elo_ratings.csv
      fixtures_2026.csv
    processed/
  notebooks/
    01_exploration.ipynb
  src/
    config.py
    data_loading.py
    preprocessing.py
    features.py
    model.py
    poisson_model.py
    predict.py
    dashboard.py
    simulate_tournament.py
    evaluation.py
  outputs/
    predictions.csv
    model_metrics.json
```

## Data Sources

Use local CSV files first. The included sample files are placeholders so the pipeline runs before real data is added.

- FIFA World Cup 2026 official schedule/results: https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026
- Historical men’s international matches, Kaggle/martj42: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017
- World Football Elo Ratings: https://www.eloratings.net/
- Optional later, The Odds API: https://the-odds-api.com/

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Raw CSV Schemas

`data/raw/historical_results.csv`

```csv
date,home_team,away_team,home_score,away_score,tournament,city,country,neutral
2025-06-10,Mexico,South Africa,1,0,Friendly,Los Angeles,United States,true
```

`data/raw/elo_ratings.csv`

```csv
date,team,elo
2026-01-01,Mexico,1765
```

A current-only Elo file with `team,elo` can be used for future fixtures, but dated Elo snapshots are preferred for model training because they avoid leaking current team strength into older matches.
The included 2026 rows are placeholders for a runnable demo. Replace them with verified World Football Elo snapshots before treating predictions as meaningful.

`data/raw/fixtures_2026.csv`

```csv
match_id,date,team_a,team_b,tournament,city,country,neutral,round
1,2026-06-11,Mexico,South Africa,FIFA World Cup 2026,Mexico City,Mexico,false,Group stage
```

## Train

```bash
python -m src.model
```

This writes:

- `outputs/models/logistic_model.joblib`
- `outputs/model_metrics.json`
- `data/processed/training_features.csv`

The split is chronological, not random. Features for each historical match are computed only from matches and Elo snapshots available before that match date.

## Generate Predictions

```bash
python3 -m src.predict
```

This trains the logistic model and writes:

- `outputs/predictions.csv`
- `data/processed/prediction_features.csv`

Prediction output schema:

```csv
match_id,date,team_a,team_b,p_team_a_win,p_draw,p_team_b_win,predicted_result,confidence
1,2026-06-11,Mexico,South Africa,0.52,0.27,0.21,team_a_win,0.52
```

To predict every scheduled match, put every match as a row in `data/raw/fixtures_2026.csv`, then run the same command. The script predicts all rows with known `team_a` and `team_b` values. Knockout placeholders such as `Winner Group A` cannot be predicted until the actual countries are known or a tournament simulator resolves them.

The repository now includes:

- `data/raw/teams_2026.csv` with all 48 teams and groups
- `data/raw/fixtures_2026.csv` with all 72 group-stage matches
- `data/raw/knockout_schedule_2026.csv` with 32 knockout placeholders
- `data/raw/players_2026.csv` for verified squad/player rows
- `data/raw/lineups_2026.csv` for official lineups once announced
- `data/raw/match_context_2026.csv` for weather, pitch, roof, and travel notes
- `data/raw/opponent_history_2026.csv` for verified head-to-head summaries

## Dashboard

Run the modern React dashboard:

```bash
cd frontend
npm install
npm run dev
```

The dashboard shows:

- match-by-match win/draw/loss probabilities
- country-level expected points and average win chances
- projected group tables from expected points
- match venue, group, date, and kickoff metadata
- engineered recent-form snapshots
- lineup, player, playing-condition, and head-to-head sections when the raw CSVs are populated
- filters by country, confidence, result, and date range
- model metrics and calibration
- raw prediction tables for debugging

The old Streamlit dashboard remains in `src/dashboard.py`, but the main UI is now the React/Vite app in `frontend/`.

## Why 100% Confidence Was Wrong

The original demo model used a small sample dataset and uncalibrated class probabilities, so some outputs collapsed toward `0%` or `100%`. That is not credible for football. Even large mismatches still have draw and upset risk.

The improved pipeline now:

- uses regularized multinomial logistic regression with `predict_proba()`
- splits training/evaluation chronologically
- calibrates probabilities on a chronological holdout when enough data is available
- uses weighted last-five-match form so newer wins and stronger goal-difference trends influence the forecast more
- adds direct head-to-head features for the most recent meeting and up to the last five meetings between the same countries
- blends lightly with a football outcome prior for small-data MVP stability
- applies a draw floor so the app does not imply draws are almost impossible
- clips probabilities with a final safety guard and renormalizes them
- writes sanity warnings to `outputs/prediction_warnings.json`
- presents country names in the UI instead of internal labels like `team_a_win`

The clipping guard is not a substitute for calibration or better data. It only prevents impossible UI outputs while the MVP still uses placeholder/sample data.

Recent form and head-to-head features are calculated chronologically. For a match on a given date, the model only sees matches played before that date, so future World Cup results cannot leak into earlier predictions.

## Evaluation

`outputs/model_metrics.json` now reports more than raw accuracy:

- accuracy and balanced accuracy
- top-2 accuracy
- log loss
- multiclass Brier score
- calibration error
- confusion matrix
- class distribution comparison
- baseline comparisons for random, Elo, FIFA ranking, macro, odds when available, and gradient boosting when enough data exists

Accuracy is a weak single metric for a 3-outcome football model. Use log loss, Brier score, and calibration to judge probability quality.

## Expected Goals And Scorelines

The goal model is separate from the result classifier. It trains a team-opponent `PoissonRegressor` model from two rows per historical match: one from each country's attacking perspective. This helps the model learn goals-for as a function of the team's attack, the opponent's defensive weakness, Elo/FIFA strength, and match context.

For each fixture, it predicts:

- raw expected goals for Team A
- raw expected goals for Team B
- adjusted expected goals after blending recent attack/defense trends and strength differences

Those expected goals are not exact final-score predictions. They are scoring-rate estimates. For each fixture, the app builds a Poisson score matrix from `0-0` through `6-6`, renormalizes the matrix, and derives:

- Team A win probability by summing scorelines where Team A scores more
- draw probability by summing `0-0`, `1-1`, `2-2`, and so on
- Team B win probability by summing scorelines where Team B scores more
- most likely scoreline and top five scorelines
- over 2.5 goals probability
- both teams to score probability

The adjusted goal layer uses rolling goal features from matches played before the fixture:

- goals scored/conceded over the last 5, 10, and 15 matches
- shrunk rolling averages so tiny samples do not overreact
- recent attack strength and defensive weakness
- Team A attack versus Team B defense, and the reverse
- expected total-goal environment
- Elo/FIFA fallback priors only when local goal history is sparse

The app writes `outputs/goal_model_diagnostics.json` to detect scoreline collapse. It reports expected-goal distributions, most common top scorelines, the share of `1-1` top scorelines, draw probability, over-2.5 probability, and suspicious cases where a favorite still has a draw as the top single scoreline.

If the diagnostics warn that expected totals are too uniform, that usually means the local historical CSV does not contain enough recent matches for the fixture teams. The included sample data is intentionally small; replace it with the full historical international results dataset before treating scoreline outputs as production-grade.

The UI says "Most likely single scoreline" because a single scoreline can have a low probability even when a goal-market probability is high. For example, over 2.5 goals can be likely after summing many `3+` goal outcomes, while `1-1` or `1-0` remains the highest individual scoreline.

The model writes:

- `outputs/goal_model_metrics.json`
- `outputs/goal_model_diagnostics.json`
- `outputs/scoreline_predictions.csv`

The final prediction output keeps all three views visible:

- logistic probabilities
- Poisson scoreline probabilities
- final probabilities

The ensemble uses `60%` logistic and `40%` Poisson only when validation log loss improves over logistic alone. Otherwise the app keeps logistic as the final model and still displays the Poisson goal layer for comparison.

## 2022 World Cup Backtest

Run a pre-tournament Qatar 2022 group-stage backtest:

```bash
python3 -m src.backtesting.world_cup_2022
```

This uses `data/raw/world_cup_2022_group_stage.csv` as the evaluation target, but it only trains/builds features from matches dated before `2022-11-20`, the first 2022 World Cup fixture. Actual 2022 results are joined only after predictions are generated.

Outputs:

- `outputs/backtest_2022_predictions.csv`
- `outputs/backtest_2022_metrics.json`
- `outputs/backtest_2022_group_simulation.csv`
- `frontend/public/data/backtest_2022_predictions.json`
- `frontend/public/data/backtest_2022_metrics.json`
- `frontend/public/data/backtest_2022_group_simulation.json`

The included sample historical dataset is intentionally small, so the backtest falls back to the Elo plus recent-form/head-to-head probability path when there are not enough pre-tournament rows to train logistic regression honestly. Add the full martj42 historical results CSV to make this a stronger test of the calibrated logistic model.

## Richer Data Inputs

Optional macro country inputs live in:

```text
data/raw/country_macro/
  population.csv
  development.csv
  climate.csv
  fifa_rankings.csv
```

Expected schemas:

```csv
country,population,area_km2,population_density
country,hdi,gdp_per_capita,life_expectancy,education_index
country,average_temperature,temperature_zone,climate_zone,koppen_climate
date,country,rank,points
```

Optional bookmaker odds live in:

```text
data/raw/odds/match_odds.csv
```

Schema:

```csv
match_id,date,team_a,team_b,odds_team_a_win,odds_draw,odds_team_b_win,bookmaker,updated_at
```

Decimal odds are converted to implied probabilities and de-vigged by normalizing the raw `1 / odds` probabilities.

## Data Quality

Run:

```bash
python3 -m src.data_quality
```

This writes:

- `outputs/data_quality_report.json`
- `frontend/public/data/data_quality_report.json`

The report checks missing historical teams, missing Elo, missing FIFA rankings, missing macro data, missing odds, duplicated fixtures, and possible future-data leakage.

## Tournament Simulation

Run the full simulator:

```bash
python3 -m src.simulation.simulate_tournament
```

Default simulation count is `10,000`. It writes:

- `outputs/tournament_simulation_summary.csv`
- `outputs/world_cup_winner_probabilities.csv`
- `outputs/country_paths.json`

The simulator:

- simulates group-stage scorelines from the Poisson score matrix when expected goals are available
- ranks groups by points, goal difference, goals scored, and random fallback tiebreak
- selects 32 knockout teams using top two plus best third-place teams
- simulates knockout scorelines and resolves drawn knockout matches with relative win strength
- estimates each country’s probability of reaching every round and winning the World Cup
- builds probabilistic likely paths and opponents for each country

Knockout paths are not deterministic bracket promises. They are Monte Carlo estimates based on simulated tournaments.

## Current Features

- Elo for both teams and Elo difference
- Recent form over last 5 and 10 matches
- Recent goals scored and conceded over last 10 matches
- Recent goal-difference difference
- Tournament importance/category
- Neutral venue flag
- Host flags for Canada, Mexico, and United States
- Rest days when available

## Model Evaluation

The logistic model reports:

- Log loss
- Accuracy
- Multiclass Brier score
- Confidence calibration bins

Metrics are stored in `outputs/model_metrics.json`.

## Limitations

This MVP is intentionally simple. It does not yet model squads, player availability, tactical matchups, travel distance, injuries, bookmaker odds, xG, lineup strength, or live result updates. Small sample data is only for smoke testing; useful predictions require a much larger historical dataset and properly dated Elo snapshots.

TODO:

- Add injuries and confirmed lineups
- Add squad value and player-level strength
- Add bookmaker odds as optional comparison features
- Add xG and shot-quality data
- Add live schedule/result updates
- Add tournament simulation with group tables, tie-breakers, and knockout bracket dependencies
- Add web app/API layer after the modeling interface stabilizes
