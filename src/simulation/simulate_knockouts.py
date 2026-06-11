from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation.simulate_match import simulate_knockout_winner


STAGES = ["Round of 32", "Round of 16", "Quarterfinal", "Semifinal", "Final"]


def simulate_knockout_rounds(
    qualified: list[str],
    predictions: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[str, dict[str, str], dict[str, dict[str, str]]]:
    teams = qualified[:]
    rng.shuffle(teams)
    reached: dict[str, str] = {team: "Round of 32" for team in teams}
    opponents: dict[str, dict[str, str]] = {team: {} for team in qualified}

    for stage in STAGES:
        winners = []
        for index in range(0, len(teams), 2):
            team_a = teams[index]
            team_b = teams[index + 1]
            matchup = _matchup_probabilities(team_a, team_b, predictions)
            opponents.setdefault(team_a, {})[stage] = team_b
            opponents.setdefault(team_b, {})[stage] = team_a
            winner = simulate_knockout_winner(matchup, rng)
            winners.append(winner)
            reached[winner] = _next_stage(stage)
        teams = winners
        if len(teams) == 1:
            return teams[0], reached, opponents
    return teams[0], reached, opponents


def _matchup_probabilities(team_a: str, team_b: str, predictions: pd.DataFrame) -> pd.Series:
    direct = predictions[
        ((predictions["team_a"] == team_a) & (predictions["team_b"] == team_b))
        | ((predictions["team_a"] == team_b) & (predictions["team_b"] == team_a))
    ]
    if not direct.empty:
        row = direct.iloc[0].copy()
        if row["team_a"] == team_a:
            return row
        return pd.Series(
            {
                "team_a": team_a,
                "team_b": team_b,
                "p_team_a_win": row["p_team_b_win"],
                "p_draw": row["p_draw"],
                "p_team_b_win": row["p_team_a_win"],
            }
        )
    return pd.Series(
        {
            "team_a": team_a,
            "team_b": team_b,
            "p_team_a_win": 0.365,
            "p_draw": 0.27,
            "p_team_b_win": 0.365,
        }
    )


def _next_stage(stage: str) -> str:
    if stage == "Round of 32":
        return "Round of 16"
    if stage == "Round of 16":
        return "Quarterfinal"
    if stage == "Quarterfinal":
        return "Semifinal"
    if stage == "Semifinal":
        return "Final"
    return "Winner"
