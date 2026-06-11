from __future__ import annotations

import json

import pandas as pd

from src import config
from src.data_loading import (
    ensure_project_directories,
    load_climate,
    load_development,
    load_elo_ratings,
    load_fifa_rankings,
    load_historical_results,
    load_match_odds,
    load_population,
    load_world_cup_fixtures,
)
from src.preprocessing import (
    preprocess_elo_ratings,
    preprocess_fixtures,
    preprocess_fifa_rankings,
    preprocess_historical_results,
)


DATA_QUALITY_REPORT_PATH = config.OUTPUTS_DIR / "data_quality_report.json"


def run_data_quality_checks() -> dict[str, object]:
    ensure_project_directories()
    fixtures = preprocess_fixtures(load_world_cup_fixtures())
    historical = preprocess_historical_results(load_historical_results())
    elo = preprocess_elo_ratings(load_elo_ratings())
    fifa = preprocess_fifa_rankings(load_fifa_rankings())
    odds = load_match_odds()
    population = load_population()
    development = load_development()
    climate = load_climate()

    fixture_teams = sorted(set(fixtures["team_a"]).union(fixtures["team_b"]))
    historical_teams = set(historical["team_a"]).union(historical["team_b"])
    elo_teams = set(elo["team"])
    fifa_teams = set(fifa["country"]) if not fifa.empty else set()

    report = {
        "summary": {
            "fixtures": int(len(fixtures)),
            "fixture_teams": int(len(fixture_teams)),
            "historical_matches": int(len(historical)),
            "odds_rows": int(len(odds)),
            "fifa_ranking_rows": int(len(fifa)),
            "population_rows": int(len(population)),
            "development_rows": int(len(development)),
            "climate_rows": int(len(climate)),
        },
        "warnings": [],
        "missing": {
            "teams_missing_historical_results": sorted(set(fixture_teams) - historical_teams),
            "teams_missing_elo": sorted(set(fixture_teams) - elo_teams),
            "teams_missing_fifa_ranking": sorted(set(fixture_teams) - fifa_teams),
            "teams_missing_population": _missing_country_rows(fixture_teams, population),
            "teams_missing_development": _missing_country_rows(fixture_teams, development),
            "teams_missing_climate": _missing_country_rows(fixture_teams, climate),
            "teams_missing_odds": fixture_teams if odds.empty else [],
        },
        "duplicates": {
            "duplicated_fixture_rows": int(fixtures.duplicated(subset=["date", "team_a", "team_b"]).sum()),
            "duplicated_match_ids": int(fixtures.duplicated(subset=["match_id"]).sum()),
        },
        "leakage_checks": {
            "historical_results_after_first_fixture": int(
                (historical["date"] >= fixtures["date"].min()).sum()
            ),
            "note": "Historical rows dated on or after the first fixture should be reviewed before training.",
        },
    }

    if odds.empty:
        report["warnings"].append("Odds data is missing or empty; odds features and bookmaker baseline are disabled.")
    if fifa.empty:
        report["warnings"].append("FIFA rankings are missing or empty; FIFA baseline uses neutral defaults.")
    if population.empty or development.empty or climate.empty:
        report["warnings"].append("Macro country datasets are missing or empty; macro features use neutral defaults.")
    if report["duplicates"]["duplicated_match_ids"] > 0:
        report["warnings"].append("Duplicated fixture match IDs detected.")

    with DATA_QUALITY_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    _export_frontend(report)
    return report


def _missing_country_rows(countries: list[str], frame: pd.DataFrame) -> list[str]:
    if frame.empty or "country" not in frame.columns:
        return countries
    return sorted(set(countries) - set(frame["country"]))


def _export_frontend(report: dict[str, object]) -> None:
    config.FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.FRONTEND_DATA_DIR / "data_quality_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    print(json.dumps(run_data_quality_checks(), indent=2))
