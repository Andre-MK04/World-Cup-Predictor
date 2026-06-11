from __future__ import annotations

from dataclasses import dataclass
from math import exp, factorial

import numpy as np

from src import config
from src.goals.dixon_coles import apply_dixon_coles_adjustment


@dataclass(frozen=True)
class ScorelineSummary:
    expected_goals_team_a: float
    expected_goals_team_b: float
    p_team_a_win: float
    p_draw: float
    p_team_b_win: float
    most_likely_score: str
    top_scorelines: list[dict[str, float | str]]
    expected_total_goals: float
    both_teams_to_score_probability: float
    over_2_5_goals_probability: float
    under_2_5_goals_probability: float


def score_probability_matrix(
    expected_goals_team_a: float,
    expected_goals_team_b: float,
    max_goals: int = config.SCORE_MATRIX_MAX_GOALS,
) -> np.ndarray:
    lambda_a = _clamp_expected_goals(expected_goals_team_a)
    lambda_b = _clamp_expected_goals(expected_goals_team_b)
    goals = np.arange(max_goals + 1)
    probs_a = np.array([_poisson_probability(int(goal), lambda_a) for goal in goals])
    probs_b = np.array([_poisson_probability(int(goal), lambda_b) for goal in goals])
    matrix = np.outer(probs_a, probs_b)
    if config.ENABLE_DIXON_COLES:
        matrix = apply_dixon_coles_adjustment(matrix, lambda_a, lambda_b, config.DIXON_COLES_RHO)
    total = float(matrix.sum())
    if total <= 0:
        raise ValueError("Score matrix has zero probability mass.")
    return matrix / total


def summarize_score_matrix(
    expected_goals_team_a: float,
    expected_goals_team_b: float,
    max_goals: int = config.SCORE_MATRIX_MAX_GOALS,
    top_n: int = 5,
) -> ScorelineSummary:
    lambda_a = _clamp_expected_goals(expected_goals_team_a)
    lambda_b = _clamp_expected_goals(expected_goals_team_b)
    matrix = score_probability_matrix(lambda_a, lambda_b, max_goals=max_goals)
    if not np.isclose(matrix.sum(), 1.0, atol=1e-8):
        raise ValueError("Normalized score matrix must sum to 1.")

    team_a_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    team_b_win = float(np.triu(matrix, 1).sum())
    result_total = team_a_win + draw + team_b_win
    if not np.isclose(result_total, 1.0, atol=1e-8):
        raise ValueError("Score-derived result probabilities must sum to 1.")

    scorelines = []
    both_teams_to_score = 0.0
    over_2_5 = 0.0
    for goals_a in range(max_goals + 1):
        for goals_b in range(max_goals + 1):
            probability = float(matrix[goals_a, goals_b])
            scorelines.append(
                {
                    "score": f"{goals_a}-{goals_b}",
                    "probability": probability,
                    "team_a_goals": float(goals_a),
                    "team_b_goals": float(goals_b),
                }
            )
            if goals_a > 0 and goals_b > 0:
                both_teams_to_score += probability
            if goals_a + goals_b > 2.5:
                over_2_5 += probability

    top_scorelines = sorted(scorelines, key=lambda row: float(row["probability"]), reverse=True)[:top_n]
    return ScorelineSummary(
        expected_goals_team_a=lambda_a,
        expected_goals_team_b=lambda_b,
        p_team_a_win=team_a_win,
        p_draw=draw,
        p_team_b_win=team_b_win,
        most_likely_score=str(top_scorelines[0]["score"]),
        top_scorelines=[
            {"score": str(row["score"]), "probability": float(row["probability"])}
            for row in top_scorelines
        ],
        expected_total_goals=lambda_a + lambda_b,
        both_teams_to_score_probability=float(both_teams_to_score),
        over_2_5_goals_probability=float(over_2_5),
        under_2_5_goals_probability=float(1.0 - over_2_5),
    )


def score_matrix_sanity_checks(summaries: list[ScorelineSummary]) -> list[dict[str, object]]:
    warnings: list[dict[str, object]] = []
    if not summaries:
        return warnings

    average_draw = float(np.mean([summary.p_draw for summary in summaries]))
    if average_draw < 0.15:
        warnings.append({"level": "warning", "message": "Average Poisson draw probability is below 15%."})
    if average_draw > 0.40:
        warnings.append({"level": "warning", "message": "Average Poisson draw probability is above 40%."})

    for index, summary in enumerate(summaries):
        if summary.expected_goals_team_a < 0 or summary.expected_goals_team_b < 0:
            warnings.append({"level": "error", "row": index, "message": "Expected goals cannot be negative."})
        if max(summary.expected_goals_team_a, summary.expected_goals_team_b) > config.EXPECTED_GOALS_MAX:
            warnings.append({"level": "warning", "row": index, "message": "Expected goals were above the configured maximum."})
        if summary.p_draw < 0.15 and abs(summary.expected_goals_team_a - summary.expected_goals_team_b) < 0.25:
            warnings.append({"level": "warning", "row": index, "message": "Balanced match has a low Poisson draw probability."})
        if summary.top_scorelines and float(summary.top_scorelines[0]["probability"]) > 0.35:
            warnings.append({"level": "warning", "row": index, "message": "Top scoreline probability is unusually high."})
    return warnings


def _clamp_expected_goals(value: float) -> float:
    if not np.isfinite(value):
        value = 1.2
    return float(np.clip(value, config.EXPECTED_GOALS_MIN, config.EXPECTED_GOALS_MAX))


def _poisson_probability(goals: int, expected_goals: float) -> float:
    return float(exp(-expected_goals) * expected_goals**goals / factorial(goals))
