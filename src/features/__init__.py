from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from src import config
from src.features.head_to_head import (
    HeadToHeadRecord,
    head_to_head_features,
    head_to_head_key,
    record_from_completed_match as head_to_head_record_from_completed_match,
)
from src.features.macro_country_features import macro_features
from src.features.match_context import context_features
from src.features.odds_features import odds_features_for_match, prepare_odds_features
from src.features.team_form import TeamMatchRecord, records_from_completed_match, rolling_team_stats
from src.features.team_strength import (
    build_dated_lookup,
    lookup_dated_value,
    squad_strength_features,
)


def create_training_features(
    matches: pd.DataFrame,
    elo_ratings: pd.DataFrame,
    fifa_rankings: pd.DataFrame | None = None,
    teams: pd.DataFrame | None = None,
    macro: dict[str, pd.DataFrame] | None = None,
    odds: pd.DataFrame | None = None,
    squad_strength: pd.DataFrame | None = None,
) -> pd.DataFrame:
    return _create_feature_frame(
        matches,
        elo_ratings,
        fifa_rankings=fifa_rankings,
        teams=teams,
        macro=macro,
        odds=odds,
        squad_strength=squad_strength,
        include_labels=True,
    )


def create_prediction_features(
    fixtures: pd.DataFrame,
    historical_matches: pd.DataFrame,
    elo_ratings: pd.DataFrame,
    fifa_rankings: pd.DataFrame | None = None,
    teams: pd.DataFrame | None = None,
    macro: dict[str, pd.DataFrame] | None = None,
    odds: pd.DataFrame | None = None,
    squad_strength: pd.DataFrame | None = None,
) -> pd.DataFrame:
    history = historical_matches.copy()
    history["is_fixture"] = False
    history["match_id"] = np.nan

    future = fixtures.copy()
    future["is_fixture"] = True
    future["team_a_score"] = np.nan
    future["team_b_score"] = np.nan
    future["result"] = np.nan

    combined = pd.concat([history, future], ignore_index=True, sort=False)
    featured = _create_feature_frame(
        combined,
        elo_ratings,
        fifa_rankings=fifa_rankings,
        teams=teams,
        macro=macro,
        odds=odds,
        squad_strength=squad_strength,
        include_labels=False,
    )
    return featured[featured["is_fixture"]].copy()


def _create_feature_frame(
    matches: pd.DataFrame,
    elo_ratings: pd.DataFrame,
    fifa_rankings: pd.DataFrame | None,
    teams: pd.DataFrame | None,
    macro: dict[str, pd.DataFrame] | None,
    odds: pd.DataFrame | None,
    squad_strength: pd.DataFrame | None,
    include_labels: bool,
) -> pd.DataFrame:
    elo_lookup = build_dated_lookup(elo_ratings, "team", ["elo"])
    fifa_lookup = build_dated_lookup(
        fifa_rankings if fifa_rankings is not None else pd.DataFrame(),
        "country",
        ["rank", "points"],
    )
    team_history: dict[str, list[TeamMatchRecord]] = defaultdict(list)
    head_to_head_history: dict[tuple[str, str], list[HeadToHeadRecord]] = defaultdict(list)
    rows: list[dict[str, object]] = []
    teams = teams if teams is not None else pd.DataFrame()
    macro = macro or {}
    odds = prepare_odds_features(odds if odds is not None else pd.DataFrame())
    squad_strength = squad_strength if squad_strength is not None else pd.DataFrame()

    ordered = matches.sort_values(
        ["date", "is_fixture" if "is_fixture" in matches.columns else "team_a"]
    ).copy()

    for match_date, same_day in ordered.groupby("date", sort=True):
        pending_records: list[tuple[str, TeamMatchRecord]] = []
        pending_head_to_head_records: list[HeadToHeadRecord] = []
        for _, match in same_day.iterrows():
            rows.append(
                _features_for_match(
                    match,
                    match_date,
                    team_history,
                    head_to_head_history,
                    elo_lookup,
                    fifa_lookup,
                    teams,
                    macro,
                    odds,
                    squad_strength,
                )
            )
            if pd.notna(match.get("team_a_score")) and pd.notna(match.get("team_b_score")):
                pending_records.extend(records_from_completed_match(match, match_date))
                pending_head_to_head_records.append(
                    head_to_head_record_from_completed_match(match, match_date)
                )

        for team, record in pending_records:
            team_history[team].append(record)
        for record in pending_head_to_head_records:
            head_to_head_history[head_to_head_key(record.team_a, record.team_b)].append(record)

    feature_frame = pd.DataFrame(rows)
    if include_labels:
        feature_frame = feature_frame.dropna(subset=["result"])
    return feature_frame


def _features_for_match(
    match: pd.Series,
    match_date: pd.Timestamp,
    team_history: dict[str, list[TeamMatchRecord]],
    head_to_head_history: dict[tuple[str, str], list[HeadToHeadRecord]],
    elo_lookup: dict[str, pd.DataFrame],
    fifa_lookup: dict[str, pd.DataFrame],
    teams: pd.DataFrame,
    macro: dict[str, pd.DataFrame],
    odds: pd.DataFrame,
    squad_strength: pd.DataFrame,
) -> dict[str, object]:
    team_a = match["team_a"]
    team_b = match["team_b"]
    stats_a = rolling_team_stats(team_history[team_a], match_date)
    stats_b = rolling_team_stats(team_history[team_b], match_date)
    h2h = head_to_head_features(
        head_to_head_history[head_to_head_key(team_a, team_b)],
        match_date,
        team_a,
        team_b,
    )
    is_fixture = bool(match.get("is_fixture", False))

    elo_team_a = lookup_dated_value(team_a, match_date, elo_lookup, "elo", config.DEFAULT_ELO, is_fixture)
    elo_team_b = lookup_dated_value(team_b, match_date, elo_lookup, "elo", config.DEFAULT_ELO, is_fixture)
    fifa_rank_team_a = lookup_dated_value(team_a, match_date, fifa_lookup, "rank", 100.0, is_fixture)
    fifa_rank_team_b = lookup_dated_value(team_b, match_date, fifa_lookup, "rank", 100.0, is_fixture)
    fifa_points_team_a = lookup_dated_value(team_a, match_date, fifa_lookup, "points", 1200.0, is_fixture)
    fifa_points_team_b = lookup_dated_value(team_b, match_date, fifa_lookup, "points", 1200.0, is_fixture)

    context = context_features(team_a, team_b, match, teams)
    macro_values = macro_features(team_a, team_b, macro)
    squad_values = squad_strength_features(team_a, team_b, squad_strength)
    odds_values = odds_features_for_match(match.get("match_id", np.nan), odds)

    rest_a = stats_a["rest_days"]
    rest_b = stats_b["rest_days"]

    row: dict[str, object] = {
        "match_id": match.get("match_id", np.nan),
        "date": match_date,
        "team_a": team_a,
        "team_b": team_b,
        "result": match.get("result", np.nan),
        "team_a_score": match.get("team_a_score", np.nan),
        "team_b_score": match.get("team_b_score", np.nan),
        "tournament": match.get("tournament", "Unknown"),
        "group": match.get("group", ""),
        "stadium": match.get("stadium", ""),
        "city": match.get("city", ""),
        "country": match.get("country", ""),
        "kickoff_local": match.get("kickoff_local", ""),
        "round": match.get("round", ""),
        "is_fixture": is_fixture,
        "elo_team_a": elo_team_a,
        "elo_team_b": elo_team_b,
        "elo_diff": elo_team_a - elo_team_b,
        "fifa_rank_team_a": fifa_rank_team_a,
        "fifa_rank_team_b": fifa_rank_team_b,
        "fifa_rank_diff": fifa_rank_team_a - fifa_rank_team_b,
        "fifa_points_team_a": fifa_points_team_a,
        "fifa_points_team_b": fifa_points_team_b,
        "fifa_points_diff": fifa_points_team_a - fifa_points_team_b,
        "recent_form_team_a_last_5": stats_a["form_5"],
        "recent_form_team_b_last_5": stats_b["form_5"],
        "recent_form_diff_last_5": stats_a["form_5"] - stats_b["form_5"],
        "weighted_form_team_a_last_5": stats_a["weighted_form_5"],
        "weighted_form_team_b_last_5": stats_b["weighted_form_5"],
        "weighted_form_diff_last_5": stats_a["weighted_form_5"] - stats_b["weighted_form_5"],
        "recent_form_team_a_last_10": stats_a["form_10"],
        "recent_form_team_b_last_10": stats_b["form_10"],
        "recent_form_diff_last_10": stats_a["form_10"] - stats_b["form_10"],
        "recent_form_5_team_a": stats_a["form_5"],
        "recent_form_5_team_b": stats_b["form_5"],
        "recent_form_10_team_a": stats_a["form_10"],
        "recent_form_10_team_b": stats_b["form_10"],
        "recent_form_5_diff": stats_a["form_5"] - stats_b["form_5"],
        "recent_form_10_diff": stats_a["form_10"] - stats_b["form_10"],
        "goals_for_last_5_team_a": stats_a["goals_for_5"],
        "goals_for_last_5_team_b": stats_b["goals_for_5"],
        "goals_against_last_5_team_a": stats_a["goals_against_5"],
        "goals_against_last_5_team_b": stats_b["goals_against_5"],
        "goals_for_last_10_team_a": stats_a["goals_for_10"],
        "goals_for_last_10_team_b": stats_b["goals_for_10"],
        "goals_against_last_10_team_a": stats_a["goals_against_10"],
        "goals_against_last_10_team_b": stats_b["goals_against_10"],
        "goals_for_last_15_team_a": stats_a["goals_for_15"],
        "goals_for_last_15_team_b": stats_b["goals_for_15"],
        "goals_against_last_15_team_a": stats_a["goals_against_15"],
        "goals_against_last_15_team_b": stats_b["goals_against_15"],
        "matches_last_5_team_a": stats_a["matches_last_5"],
        "matches_last_5_team_b": stats_b["matches_last_5"],
        "matches_last_10_team_a": stats_a["matches_last_10"],
        "matches_last_10_team_b": stats_b["matches_last_10"],
        "matches_last_15_team_a": stats_a["matches_last_15"],
        "matches_last_15_team_b": stats_b["matches_last_15"],
        "avg_goals_for_last_5_team_a": stats_a["avg_goals_for_5"],
        "avg_goals_for_last_5_team_b": stats_b["avg_goals_for_5"],
        "avg_goals_for_last_10_team_a": stats_a["avg_goals_for_10"],
        "avg_goals_for_last_10_team_b": stats_b["avg_goals_for_10"],
        "avg_goals_for_last_15_team_a": stats_a["avg_goals_for_15"],
        "avg_goals_for_last_15_team_b": stats_b["avg_goals_for_15"],
        "avg_goals_against_last_5_team_a": stats_a["avg_goals_against_5"],
        "avg_goals_against_last_5_team_b": stats_b["avg_goals_against_5"],
        "avg_goals_against_last_10_team_a": stats_a["avg_goals_against_10"],
        "avg_goals_against_last_10_team_b": stats_b["avg_goals_against_10"],
        "avg_goals_against_last_15_team_a": stats_a["avg_goals_against_15"],
        "avg_goals_against_last_15_team_b": stats_b["avg_goals_against_15"],
        "avg_total_goals_last_10_team_a": stats_a["avg_total_goals_10"],
        "avg_total_goals_last_10_team_b": stats_b["avg_total_goals_10"],
        "goals_for_weighted_recent_team_a": stats_a["goals_for_weighted_recent"],
        "goals_for_weighted_recent_team_b": stats_b["goals_for_weighted_recent"],
        "goals_against_weighted_recent_team_a": stats_a["goals_against_weighted_recent"],
        "goals_against_weighted_recent_team_b": stats_b["goals_against_weighted_recent"],
        "scored_2plus_rate_last_10_team_a": stats_a["scored_2plus_rate_last_10"],
        "scored_2plus_rate_last_10_team_b": stats_b["scored_2plus_rate_last_10"],
        "scored_3plus_rate_last_10_team_a": stats_a["scored_3plus_rate_last_10"],
        "scored_3plus_rate_last_10_team_b": stats_b["scored_3plus_rate_last_10"],
        "failed_to_score_rate_last_10_team_a": stats_a["failed_to_score_rate_last_10"],
        "failed_to_score_rate_last_10_team_b": stats_b["failed_to_score_rate_last_10"],
        "conceded_2plus_rate_last_10_team_a": stats_a["conceded_2plus_rate_last_10"],
        "conceded_2plus_rate_last_10_team_b": stats_b["conceded_2plus_rate_last_10"],
        "conceded_3plus_rate_last_10_team_a": stats_a["conceded_3plus_rate_last_10"],
        "conceded_3plus_rate_last_10_team_b": stats_b["conceded_3plus_rate_last_10"],
        "clean_sheet_rate_last_10_team_a": stats_a["clean_sheet_rate_last_10"],
        "clean_sheet_rate_last_10_team_b": stats_b["clean_sheet_rate_last_10"],
        "goals_scored_last_10_team_a": stats_a["goals_for_10"],
        "goals_scored_last_10_team_b": stats_b["goals_for_10"],
        "goals_conceded_last_10_team_a": stats_a["goals_against_10"],
        "goals_conceded_last_10_team_b": stats_b["goals_against_10"],
        "clean_sheets_last_10_team_a": stats_a["clean_sheets_last_10"],
        "clean_sheets_last_10_team_b": stats_b["clean_sheets_last_10"],
        "failed_to_score_last_10_team_a": stats_a["failed_to_score_last_10"],
        "failed_to_score_last_10_team_b": stats_b["failed_to_score_last_10"],
        "win_rate_last_10_team_a": stats_a["win_rate_last_10"],
        "win_rate_last_10_team_b": stats_b["win_rate_last_10"],
        "win_rate_last_5_team_a": stats_a["win_rate_last_5"],
        "win_rate_last_5_team_b": stats_b["win_rate_last_5"],
        "win_rate_diff_last_5": stats_a["win_rate_last_5"] - stats_b["win_rate_last_5"],
        "draw_rate_last_10_team_a": stats_a["draw_rate_last_10"],
        "draw_rate_last_10_team_b": stats_b["draw_rate_last_10"],
        "draw_rate_last_5_team_a": stats_a["draw_rate_last_5"],
        "draw_rate_last_5_team_b": stats_b["draw_rate_last_5"],
        "loss_rate_last_10_team_a": stats_a["loss_rate_last_10"],
        "loss_rate_last_10_team_b": stats_b["loss_rate_last_10"],
        "loss_rate_last_5_team_a": stats_a["loss_rate_last_5"],
        "loss_rate_last_5_team_b": stats_b["loss_rate_last_5"],
        "loss_rate_diff_last_5": stats_a["loss_rate_last_5"] - stats_b["loss_rate_last_5"],
        "average_goal_difference_last_10_team_a": stats_a["average_goal_difference_last_10"],
        "average_goal_difference_last_10_team_b": stats_b["average_goal_difference_last_10"],
        "goal_difference_last_10_team_a": stats_a["goal_diff_10"],
        "goal_difference_last_10_team_b": stats_b["goal_diff_10"],
        "goal_difference_last_10_diff": stats_a["goal_diff_10"] - stats_b["goal_diff_10"],
        "rest_days_team_a": rest_a,
        "rest_days_team_b": rest_b,
        "rest_days_diff": _nan_diff(rest_a, rest_b),
        "previous_world_cup_winner_team_a": 0,
        "previous_world_cup_winner_team_b": 0,
        "previous_world_cup_semifinalist_team_a": 0,
        "previous_world_cup_semifinalist_team_b": 0,
        "previous_world_cup_quarterfinalist_team_a": 0,
        "previous_world_cup_quarterfinalist_team_b": 0,
        "world_cup_titles_team_a": 0,
        "world_cup_titles_team_b": 0,
        "world_cup_final_appearances_team_a": 0,
        "world_cup_final_appearances_team_b": 0,
        "world_cup_recent_performance_score_team_a": 0,
        "world_cup_recent_performance_score_team_b": 0,
    }
    row.update(h2h)
    row.update(context)
    row.update(macro_values)
    row.update(squad_values)
    row.update(odds_values)
    return row


def _nan_diff(value_a: float, value_b: float) -> float:
    if pd.isna(value_a) or pd.isna(value_b):
        return np.nan
    return float(value_a - value_b)
