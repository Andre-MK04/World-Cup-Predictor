from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class HeadToHeadRecord:
    date: pd.Timestamp
    team_a: str
    team_b: str
    goals_a: float
    goals_b: float


def head_to_head_key(team_a: str, team_b: str) -> tuple[str, str]:
    return tuple(sorted([str(team_a), str(team_b)]))


def head_to_head_features(
    records: list[HeadToHeadRecord],
    match_date: pd.Timestamp,
    team_a: str,
    team_b: str,
) -> dict[str, float]:
    previous = [record for record in records if record.date < match_date]
    last_5 = previous[-5:]

    if not last_5:
        return {
            "h2h_matches_last_5": 0.0,
            "h2h_team_a_wins_last_5": 0.0,
            "h2h_team_b_wins_last_5": 0.0,
            "h2h_draws_last_5": 0.0,
            "h2h_points_per_match_team_a_last_5": 1.0,
            "h2h_points_per_match_team_b_last_5": 1.0,
            "h2h_points_per_match_diff_last_5": 0.0,
            "h2h_goal_diff_team_a_last_5": 0.0,
            "h2h_last_match_team_a_points": 1.0,
            "h2h_last_match_goal_diff_team_a": 0.0,
        }

    team_a_points = []
    team_b_points = []
    team_a_goal_diffs = []

    for record in last_5:
        goals_for_a, goals_for_b = _goals_from_current_perspective(record, team_a, team_b)
        points_a, points_b = _points_from_scores(goals_for_a, goals_for_b)
        team_a_points.append(points_a)
        team_b_points.append(points_b)
        team_a_goal_diffs.append(goals_for_a - goals_for_b)

    last_goals_a, last_goals_b = _goals_from_current_perspective(previous[-1], team_a, team_b)
    last_points_a, _ = _points_from_scores(last_goals_a, last_goals_b)

    match_count = float(len(last_5))
    team_a_wins = float(sum(points == 3 for points in team_a_points))
    team_b_wins = float(sum(points == 3 for points in team_b_points))
    draws = float(sum(points == 1 for points in team_a_points))
    points_per_match_a = float(sum(team_a_points) / match_count)
    points_per_match_b = float(sum(team_b_points) / match_count)

    return {
        "h2h_matches_last_5": match_count,
        "h2h_team_a_wins_last_5": team_a_wins,
        "h2h_team_b_wins_last_5": team_b_wins,
        "h2h_draws_last_5": draws,
        "h2h_points_per_match_team_a_last_5": points_per_match_a,
        "h2h_points_per_match_team_b_last_5": points_per_match_b,
        "h2h_points_per_match_diff_last_5": points_per_match_a - points_per_match_b,
        "h2h_goal_diff_team_a_last_5": float(sum(team_a_goal_diffs)),
        "h2h_last_match_team_a_points": float(last_points_a),
        "h2h_last_match_goal_diff_team_a": float(last_goals_a - last_goals_b),
    }


def record_from_completed_match(match: pd.Series, match_date: pd.Timestamp) -> HeadToHeadRecord:
    return HeadToHeadRecord(
        date=match_date,
        team_a=str(match["team_a"]),
        team_b=str(match["team_b"]),
        goals_a=float(match["team_a_score"]),
        goals_b=float(match["team_b_score"]),
    )


def _goals_from_current_perspective(
    record: HeadToHeadRecord,
    team_a: str,
    team_b: str,
) -> tuple[float, float]:
    if record.team_a == team_a and record.team_b == team_b:
        return record.goals_a, record.goals_b
    if record.team_a == team_b and record.team_b == team_a:
        return record.goals_b, record.goals_a
    raise ValueError("Head-to-head record does not match the requested teams.")


def _points_from_scores(score_a: float, score_b: float) -> tuple[int, int]:
    if score_a > score_b:
        return 3, 0
    if score_a < score_b:
        return 0, 3
    return 1, 1
