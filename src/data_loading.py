from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config


def ensure_project_directories() -> None:
    for directory in [
        config.RAW_DATA_DIR,
        config.PROCESSED_DATA_DIR,
        config.OUTPUTS_DIR,
        config.MODELS_DIR,
        config.COUNTRY_MACRO_DIR,
        config.ODDS_DIR,
        config.FRONTEND_DATA_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def load_historical_results(path: Path | str = config.HISTORICAL_RESULTS_PATH) -> pd.DataFrame:
    """Load historical international match results.

    Expected martj42-style columns:
    date, home_team, away_team, home_score, away_score, tournament, city, country, neutral
    """
    return _read_csv(path)


def load_elo_ratings(path: Path | str = config.ELO_RATINGS_PATH) -> pd.DataFrame:
    """Load Elo ratings.

    Preferred schema is one row per team snapshot:
    date, team, elo

    A current-only file without a date column can also be used for future fixture
    prediction, but it will not be used as historical training signal.
    """
    return _read_csv(path)


def load_world_cup_fixtures(path: Path | str = config.FIXTURES_2026_PATH) -> pd.DataFrame:
    """Load World Cup 2026 fixtures.

    Expected columns:
    match_id, date, team_a, team_b, tournament, city, country, neutral, round
    """
    return _read_csv(path)


def load_teams(path: Path | str = config.TEAMS_2026_PATH) -> pd.DataFrame:
    return _read_csv(path)


def load_knockout_schedule(path: Path | str = config.KNOCKOUT_SCHEDULE_2026_PATH) -> pd.DataFrame:
    return _read_csv(path)


def load_match_context(path: Path | str = config.MATCH_CONTEXT_2026_PATH) -> pd.DataFrame:
    return _read_csv(path)


def load_players(path: Path | str = config.PLAYERS_2026_PATH) -> pd.DataFrame:
    return _read_csv(path)


def load_lineups(path: Path | str = config.LINEUPS_2026_PATH) -> pd.DataFrame:
    return _read_csv(path)


def load_opponent_history(path: Path | str = config.OPPONENT_HISTORY_2026_PATH) -> pd.DataFrame:
    return _read_csv(path)


def load_population(path: Path | str = config.POPULATION_PATH) -> pd.DataFrame:
    return _read_optional_csv(path)


def load_development(path: Path | str = config.DEVELOPMENT_PATH) -> pd.DataFrame:
    return _read_optional_csv(path)


def load_climate(path: Path | str = config.CLIMATE_PATH) -> pd.DataFrame:
    return _read_optional_csv(path)


def load_fifa_rankings(path: Path | str = config.FIFA_RANKINGS_PATH) -> pd.DataFrame:
    return _read_optional_csv(path)


def load_match_odds(path: Path | str = config.MATCH_ODDS_PATH) -> pd.DataFrame:
    return _read_optional_csv(path)


def load_macro_country_data() -> dict[str, pd.DataFrame]:
    return {
        "population": load_population(),
        "development": load_development(),
        "climate": load_climate(),
    }


def _read_csv(path: Path | str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing CSV: {csv_path}. Add the raw file or run with the included sample files."
        )
    return pd.read_csv(csv_path)


def _read_optional_csv(path: Path | str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)
