from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TeamMatchRecord:
    date: pd.Timestamp
    points: int
    goals_for: float
    goals_against: float


def rolling_team_stats(records: list[TeamMatchRecord], match_date: pd.Timestamp) -> dict[str, float]:
    previous = [record for record in records if record.date < match_date]
    last_5 = previous[-5:]
    last_10 = previous[-10:]
    last_15 = previous[-15:]

    rest_days = np.nan
    if previous:
        rest_days = float((match_date - previous[-1].date).days)

    return {
        "form_5": _points_per_match(last_5),
        "form_10": _points_per_match(last_10),
        "weighted_form_5": _weighted_recent_form(last_5),
        "matches_last_5": float(len(last_5)),
        "matches_last_10": float(len(last_10)),
        "matches_last_15": float(len(last_15)),
        "goals_for_5": float(sum(record.goals_for for record in last_5)),
        "goals_against_5": float(sum(record.goals_against for record in last_5)),
        "goals_for_10": float(sum(record.goals_for for record in last_10)),
        "goals_against_10": float(sum(record.goals_against for record in last_10)),
        "goals_for_15": float(sum(record.goals_for for record in last_15)),
        "goals_against_15": float(sum(record.goals_against for record in last_15)),
        "avg_goals_for_5": _average_goals_for(last_5),
        "avg_goals_for_10": _average_goals_for(last_10),
        "avg_goals_for_15": _average_goals_for(last_15),
        "avg_goals_against_5": _average_goals_against(last_5),
        "avg_goals_against_10": _average_goals_against(last_10),
        "avg_goals_against_15": _average_goals_against(last_15),
        "avg_total_goals_10": _average_total_goals(last_10),
        "goals_for_weighted_recent": _weighted_recent_average(last_10, "goals_for"),
        "goals_against_weighted_recent": _weighted_recent_average(last_10, "goals_against"),
        "goal_diff_10": float(sum(record.goals_for - record.goals_against for record in last_10)),
        "average_goal_difference_last_10": _average_goal_difference(last_10),
        "clean_sheets_last_10": float(sum(record.goals_against == 0 for record in last_10)),
        "failed_to_score_last_10": float(sum(record.goals_for == 0 for record in last_10)),
        "clean_sheet_rate_last_10": _rate(last_10, lambda record: record.goals_against == 0),
        "failed_to_score_rate_last_10": _rate(last_10, lambda record: record.goals_for == 0),
        "scored_2plus_rate_last_10": _rate(last_10, lambda record: record.goals_for >= 2),
        "scored_3plus_rate_last_10": _rate(last_10, lambda record: record.goals_for >= 3),
        "conceded_2plus_rate_last_10": _rate(last_10, lambda record: record.goals_against >= 2),
        "conceded_3plus_rate_last_10": _rate(last_10, lambda record: record.goals_against >= 3),
        "win_rate_last_5": _rate(last_5, lambda record: record.points == 3),
        "draw_rate_last_5": _rate(last_5, lambda record: record.points == 1),
        "loss_rate_last_5": _rate(last_5, lambda record: record.points == 0),
        "win_rate_last_10": _rate(last_10, lambda record: record.points == 3),
        "draw_rate_last_10": _rate(last_10, lambda record: record.points == 1),
        "loss_rate_last_10": _rate(last_10, lambda record: record.points == 0),
        "rest_days": rest_days,
    }


def records_from_completed_match(
    match: pd.Series,
    match_date: pd.Timestamp,
) -> list[tuple[str, TeamMatchRecord]]:
    score_a = float(match["team_a_score"])
    score_b = float(match["team_b_score"])
    points_a, points_b = _points_from_scores(score_a, score_b)
    return [
        (match["team_a"], TeamMatchRecord(match_date, points_a, score_a, score_b)),
        (match["team_b"], TeamMatchRecord(match_date, points_b, score_b, score_a)),
    ]


def _points_per_match(records: list[TeamMatchRecord]) -> float:
    if not records:
        return 1.0
    return float(sum(record.points for record in records) / len(records))


def _points_from_scores(score_a: float, score_b: float) -> tuple[int, int]:
    if score_a > score_b:
        return 3, 0
    if score_a < score_b:
        return 0, 3
    return 1, 1


def _rate(records: list[TeamMatchRecord], predicate) -> float:
    if not records:
        return 0.0
    return float(sum(predicate(record) for record in records) / len(records))


def _average_goal_difference(records: list[TeamMatchRecord]) -> float:
    if not records:
        return 0.0
    return float(sum(record.goals_for - record.goals_against for record in records) / len(records))


def _average_goals_for(records: list[TeamMatchRecord]) -> float:
    if not records:
        return 0.0
    return float(sum(record.goals_for for record in records) / len(records))


def _average_goals_against(records: list[TeamMatchRecord]) -> float:
    if not records:
        return 0.0
    return float(sum(record.goals_against for record in records) / len(records))


def _average_total_goals(records: list[TeamMatchRecord]) -> float:
    if not records:
        return 0.0
    return float(sum(record.goals_for + record.goals_against for record in records) / len(records))


def _weighted_recent_average(records: list[TeamMatchRecord], attribute: str) -> float:
    if not records:
        return 0.0
    weights = np.arange(1, len(records) + 1, dtype=float)
    values = [getattr(record, attribute) for record in records]
    return float(sum(value * weight for value, weight in zip(values, weights)) / weights.sum())


def _weighted_recent_form(records: list[TeamMatchRecord]) -> float:
    """Recent five-match form with the newest match weighted most heavily.

    The base score is weighted points per match on a 0-3 scale. A small goal
    difference term helps distinguish a narrow win streak from dominant form.
    """
    if not records:
        return 1.0

    weights = np.arange(1, len(records) + 1, dtype=float)
    total_weight = float(weights.sum())
    weighted_points = sum(record.points * weight for record, weight in zip(records, weights)) / total_weight
    weighted_goal_diff = (
        sum((record.goals_for - record.goals_against) * weight for record, weight in zip(records, weights))
        / total_weight
    )
    return float(weighted_points + 0.15 * weighted_goal_diff)
