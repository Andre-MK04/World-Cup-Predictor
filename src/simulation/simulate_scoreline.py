from __future__ import annotations

import numpy as np
import pandas as pd

from src.goals.score_matrix import score_probability_matrix


def sample_scoreline_from_matrix(
    expected_goals_team_a: float,
    expected_goals_team_b: float,
    rng: np.random.Generator,
    max_goals: int = 6,
) -> tuple[int, int]:
    matrix = score_probability_matrix(expected_goals_team_a, expected_goals_team_b, max_goals=max_goals)
    flat_index = int(rng.choice(np.arange(matrix.size), p=matrix.ravel()))
    goals_a, goals_b = np.unravel_index(flat_index, matrix.shape)
    return int(goals_a), int(goals_b)


def simulate_group_match_with_score(match: pd.Series, rng: np.random.Generator) -> tuple[str, int, int]:
    if pd.notna(match.get("expected_goals_team_a")) and pd.notna(match.get("expected_goals_team_b")):
        goals_a, goals_b = sample_scoreline_from_matrix(
            float(match["expected_goals_team_a"]),
            float(match["expected_goals_team_b"]),
            rng,
        )
        return _result_from_score(goals_a, goals_b), goals_a, goals_b
    return _fallback_result_score(match, rng)


def simulate_knockout_match_with_score(
    matchup: pd.Series,
    rng: np.random.Generator,
) -> tuple[str, int, int]:
    outcome, goals_a, goals_b = simulate_group_match_with_score(matchup, rng)
    if outcome == "draw":
        winner = resolve_knockout_draw(matchup, rng)
        return winner, goals_a, goals_b
    return str(matchup["team_a"] if outcome == "team_a_win" else matchup["team_b"]), goals_a, goals_b


def resolve_knockout_draw(matchup: pd.Series, rng: np.random.Generator) -> str:
    non_draw = np.array([matchup["p_team_a_win"], matchup["p_team_b_win"]], dtype=float)
    if non_draw.sum() <= 0:
        non_draw = np.array([0.5, 0.5], dtype=float)
    non_draw = non_draw / non_draw.sum()
    return str(rng.choice([matchup["team_a"], matchup["team_b"]], p=non_draw))


def _result_from_score(goals_a: int, goals_b: int) -> str:
    if goals_a > goals_b:
        return "team_a_win"
    if goals_a < goals_b:
        return "team_b_win"
    return "draw"


def _fallback_result_score(match: pd.Series, rng: np.random.Generator) -> tuple[str, int, int]:
    probs = np.array([match["p_team_a_win"], match["p_draw"], match["p_team_b_win"]], dtype=float)
    probs = probs / probs.sum()
    outcome = str(rng.choice(["team_a_win", "draw", "team_b_win"], p=probs))
    if outcome == "draw":
        goals = int(rng.choice([0, 1, 2], p=[0.25, 0.55, 0.20]))
        return outcome, goals, goals
    favorite_goals = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.45, 0.22, 0.08]))
    underdog_goals = int(rng.integers(0, favorite_goals))
    if outcome == "team_a_win":
        return outcome, favorite_goals, underdog_goals
    return outcome, underdog_goals, favorite_goals
