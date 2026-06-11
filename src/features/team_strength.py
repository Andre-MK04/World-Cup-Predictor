from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def build_dated_lookup(frame: pd.DataFrame, team_column: str, value_columns: list[str]) -> dict[str, pd.DataFrame]:
    if frame.empty:
        return {}
    lookup = {}
    for team, rows in frame.sort_values("date").groupby(team_column):
        lookup[str(team)] = rows[["date"] + value_columns].copy()
    return lookup


def lookup_dated_value(
    team: str,
    match_date: pd.Timestamp,
    lookup: dict[str, pd.DataFrame],
    column: str,
    default: float,
    allow_same_day: bool,
) -> float:
    if team not in lookup:
        return default
    rows = lookup[team]
    dates = rows["date"].to_numpy(dtype="datetime64[ns]")
    side = "right" if allow_same_day else "left"
    index = np.searchsorted(dates, np.datetime64(match_date), side=side) - 1
    if index < 0:
        return default
    value = rows.iloc[index][column]
    return default if pd.isna(value) else float(value)


def squad_strength_features(team_a: str, team_b: str, squad_frame: pd.DataFrame) -> dict[str, float]:
    stats_a = _squad_row(team_a, squad_frame)
    stats_b = _squad_row(team_b, squad_frame)
    return {
        "squad_market_value_team_a": stats_a["squad_market_value"],
        "squad_market_value_team_b": stats_b["squad_market_value"],
        "squad_market_value_diff": stats_a["squad_market_value"] - stats_b["squad_market_value"],
        "average_player_value_team_a": stats_a["average_player_value"],
        "average_player_value_team_b": stats_b["average_player_value"],
        "average_player_value_diff": stats_a["average_player_value"] - stats_b["average_player_value"],
        "number_of_players_top_5_leagues_team_a": stats_a["top_5_leagues_players"],
        "number_of_players_top_5_leagues_team_b": stats_b["top_5_leagues_players"],
        "top_5_leagues_player_diff": stats_a["top_5_leagues_players"] - stats_b["top_5_leagues_players"],
    }


def _squad_row(team: str, squad_frame: pd.DataFrame) -> dict[str, float]:
    defaults = {
        "squad_market_value": 0.0,
        "average_player_value": 0.0,
        "top_5_leagues_players": 0.0,
    }
    if squad_frame.empty or "team" not in squad_frame.columns:
        return defaults
    rows = squad_frame[squad_frame["team"] == team]
    if rows.empty:
        return defaults
    row = rows.iloc[-1]
    return {
        key: float(row.get(key, 0.0) if pd.notna(row.get(key, 0.0)) else 0.0)
        for key in defaults
    }
