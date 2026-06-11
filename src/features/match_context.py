from __future__ import annotations

import pandas as pd

from src import config


def tournament_importance(tournament: str) -> int:
    value = tournament.lower()
    if "world cup" in value and "qual" not in value:
        return 4
    if "qual" in value or "nations league" in value:
        return 3
    if any(term in value for term in ["euro", "copa", "afcon", "asian cup", "gold cup"]):
        return 2
    if "friendly" in value:
        return 1
    return 2


def is_host_team(team: str, match: pd.Series) -> bool:
    country = str(match.get("country", ""))
    tournament = str(match.get("tournament", ""))
    if team == country:
        return True
    is_2026_context = "2026" in tournament and country in config.HOST_COUNTRIES
    return team in config.HOST_TEAMS and is_2026_context


def context_features(team_a: str, team_b: str, match: pd.Series, teams: pd.DataFrame) -> dict[str, float]:
    continent_a = _confederation(team_a, teams)
    continent_b = _confederation(team_b, teams)
    is_neutral = int(bool(match.get("neutral", False)))
    is_host_a = int(is_host_team(team_a, match))
    is_host_b = int(is_host_team(team_b, match))
    round_name = str(match.get("round", "")).lower()
    return {
        "is_neutral_venue": is_neutral,
        "neutral_venue": is_neutral,
        "home_advantage": 0 if is_neutral else 1,
        "host_country_advantage": is_host_a - is_host_b,
        "is_host_team_a": is_host_a,
        "is_host_team_b": is_host_b,
        "continent_matchup": 0.0,
        "same_continent_match": int(continent_a != "" and continent_a == continent_b),
        "travel_distance_if_available": float(match.get("travel_distance_if_available", 0) or 0),
        "knockout_match": int("group" not in round_name and round_name != ""),
        "group_stage_match": int("group" in round_name),
        "tournament_importance": tournament_importance(str(match.get("tournament", ""))),
    }


def _confederation(team: str, teams: pd.DataFrame) -> str:
    if teams.empty or "team" not in teams.columns or "confederation" not in teams.columns:
        return ""
    rows = teams[teams["team"] == team]
    if rows.empty:
        return ""
    return str(rows.iloc[0]["confederation"])
