from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_group_match(match: pd.Series, rng: np.random.Generator) -> tuple[str, int, int]:
    probs = np.array([match["p_team_a_win"], match["p_draw"], match["p_team_b_win"]], dtype=float)
    probs = probs / probs.sum()
    outcome = rng.choice(["team_a_win", "draw", "team_b_win"], p=probs)
    if outcome == "draw":
        goals = int(rng.choice([0, 1, 2], p=[0.25, 0.55, 0.20]))
        return outcome, goals, goals
    favorite_goals = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.45, 0.22, 0.08]))
    underdog_goals = int(rng.integers(0, favorite_goals))
    if outcome == "team_a_win":
        return outcome, favorite_goals, underdog_goals
    return outcome, underdog_goals, favorite_goals


def simulate_knockout_winner(matchup: pd.Series, rng: np.random.Generator) -> str:
    probs = np.array([matchup["p_team_a_win"], matchup["p_draw"], matchup["p_team_b_win"]], dtype=float)
    probs = probs / probs.sum()
    outcome = rng.choice(["team_a_win", "draw", "team_b_win"], p=probs)
    if outcome == "team_a_win":
        return str(matchup["team_a"])
    if outcome == "team_b_win":
        return str(matchup["team_b"])
    non_draw = np.array([matchup["p_team_a_win"], matchup["p_team_b_win"]], dtype=float)
    non_draw = non_draw / non_draw.sum()
    return str(rng.choice([matchup["team_a"], matchup["team_b"]], p=non_draw))
