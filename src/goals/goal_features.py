from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import create_training_features
from src import config


GOAL_FEATURE_COLUMNS = [
    "elo_team_a",
    "elo_team_b",
    "elo_diff",
    "fifa_rank_team_a",
    "fifa_rank_team_b",
    "fifa_rank_diff",
    "recent_goals_scored_team_a_last_5",
    "recent_goals_scored_team_a_last_10",
    "recent_goals_conceded_team_a_last_5",
    "recent_goals_conceded_team_a_last_10",
    "recent_goals_scored_team_b_last_5",
    "recent_goals_scored_team_b_last_10",
    "recent_goals_conceded_team_b_last_5",
    "recent_goals_conceded_team_b_last_10",
    "avg_goals_for_last_5_team_a_shrunk",
    "avg_goals_for_last_10_team_a_shrunk",
    "avg_goals_for_last_15_team_a_shrunk",
    "avg_goals_for_last_5_team_b_shrunk",
    "avg_goals_for_last_10_team_b_shrunk",
    "avg_goals_for_last_15_team_b_shrunk",
    "avg_goals_against_last_5_team_a_shrunk",
    "avg_goals_against_last_10_team_a_shrunk",
    "avg_goals_against_last_15_team_a_shrunk",
    "avg_goals_against_last_5_team_b_shrunk",
    "avg_goals_against_last_10_team_b_shrunk",
    "avg_goals_against_last_15_team_b_shrunk",
    "goals_for_weighted_recent_team_a",
    "goals_for_weighted_recent_team_b",
    "goals_against_weighted_recent_team_a",
    "goals_against_weighted_recent_team_b",
    "goal_history_reliability_team_a",
    "goal_history_reliability_team_b",
    "attack_prior_team_a",
    "attack_prior_team_b",
    "defensive_weakness_prior_team_a",
    "defensive_weakness_prior_team_b",
    "scored_2plus_rate_last_10_team_a",
    "scored_2plus_rate_last_10_team_b",
    "scored_3plus_rate_last_10_team_a",
    "scored_3plus_rate_last_10_team_b",
    "failed_to_score_rate_last_10_team_a",
    "failed_to_score_rate_last_10_team_b",
    "conceded_2plus_rate_last_10_team_a",
    "conceded_2plus_rate_last_10_team_b",
    "conceded_3plus_rate_last_10_team_a",
    "conceded_3plus_rate_last_10_team_b",
    "clean_sheet_rate_last_10_team_a",
    "clean_sheet_rate_last_10_team_b",
    "attack_strength_team_a",
    "attack_strength_team_b",
    "defense_strength_team_a",
    "defense_strength_team_b",
    "attack_strength_diff",
    "defense_strength_diff",
    "recent_attack_team_a",
    "recent_attack_team_b",
    "recent_defensive_weakness_team_a",
    "recent_defensive_weakness_team_b",
    "team_a_attack_vs_team_b_defense",
    "team_b_attack_vs_team_a_defense",
    "attack_defense_diff",
    "total_goal_environment",
    "expected_total_goals_recent_form",
    "is_neutral_venue",
    "is_host_team_a",
    "is_host_team_b",
    "host_country_advantage",
    "tournament_importance",
    "knockout_match",
    "group_stage_match",
    "rest_days_team_a",
    "rest_days_team_b",
    "rest_days_diff",
    "squad_market_value_diff",
    "odds_implied_total_goals",
    "odds_over_under_2_5",
]


def build_goal_training_dataset(
    matches: pd.DataFrame,
    elo_ratings: pd.DataFrame,
    fifa_rankings: pd.DataFrame | None = None,
    teams: pd.DataFrame | None = None,
    macro: dict[str, pd.DataFrame] | None = None,
    odds: pd.DataFrame | None = None,
    squad_strength: pd.DataFrame | None = None,
) -> pd.DataFrame:
    feature_frame = create_training_features(
        matches,
        elo_ratings,
        fifa_rankings=fifa_rankings,
        teams=teams,
        macro=macro,
        odds=odds,
        squad_strength=squad_strength,
    )
    goal_frame = prepare_goal_features(feature_frame)
    goal_frame["goals_team_a"] = pd.to_numeric(goal_frame["team_a_score"], errors="coerce")
    goal_frame["goals_team_b"] = pd.to_numeric(goal_frame["team_b_score"], errors="coerce")
    return goal_frame.dropna(subset=["goals_team_a", "goals_team_b"]).copy()


def prepare_goal_features(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared = add_rolling_goal_features(prepared)
    prepared = add_shrunk_goal_features(prepared)
    prepared = calculate_attack_strength(prepared)
    prepared = calculate_defense_strength(prepared)
    prepared = add_attack_defense_matchups(prepared)
    prepared = add_match_context_features(prepared)
    for column in GOAL_FEATURE_COLUMNS:
        if column not in prepared.columns:
            prepared[column] = 0.0
    return prepared


def add_rolling_goal_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    mappings = {
        "recent_goals_scored_team_a_last_5": "goals_for_last_5_team_a",
        "recent_goals_scored_team_a_last_10": "goals_for_last_10_team_a",
        "recent_goals_conceded_team_a_last_5": "goals_against_last_5_team_a",
        "recent_goals_conceded_team_a_last_10": "goals_against_last_10_team_a",
        "recent_goals_scored_team_b_last_5": "goals_for_last_5_team_b",
        "recent_goals_scored_team_b_last_10": "goals_for_last_10_team_b",
        "recent_goals_conceded_team_b_last_5": "goals_against_last_5_team_b",
        "recent_goals_conceded_team_b_last_10": "goals_against_last_10_team_b",
    }
    for new_column, source_column in mappings.items():
        df[new_column] = pd.to_numeric(df.get(source_column, 0.0), errors="coerce").fillna(0.0)
    return df


def add_shrunk_goal_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    global_for, global_against, global_total = _global_goal_averages(df)
    for side in ["team_a", "team_b"]:
        for window in [5, 10, 15]:
            count = _num(df, f"matches_last_{window}_{side}")
            avg_for = _num(df, f"avg_goals_for_last_{window}_{side}")
            avg_against = _num(df, f"avg_goals_against_last_{window}_{side}")
            df[f"avg_goals_for_last_{window}_{side}_shrunk"] = _shrunk_average(
                avg_for, count, global_for
            )
            df[f"avg_goals_against_last_{window}_{side}_shrunk"] = _shrunk_average(
                avg_against, count, global_against
            )
    df["global_avg_goals_for"] = global_for
    df["global_avg_goals_against"] = global_against
    df["global_avg_total_goals"] = global_total
    return df


def calculate_attack_strength(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    # Rolling counts are totals, so divide by their windows to get per-match rates.
    df["attack_strength_team_a"] = (
        0.6 * _num(df, "avg_goals_for_last_5_team_a_shrunk")
        + 0.4 * _num(df, "avg_goals_for_last_10_team_a_shrunk")
    )
    df["attack_strength_team_b"] = (
        0.6 * _num(df, "avg_goals_for_last_5_team_b_shrunk")
        + 0.4 * _num(df, "avg_goals_for_last_10_team_b_shrunk")
    )
    for side in ["team_a", "team_b"]:
        reliability = _goal_history_reliability(df, side)
        prior = _strength_attack_prior(df, side)
        df[f"goal_history_reliability_{side}"] = reliability
        df[f"attack_prior_{side}"] = prior
        df[f"attack_strength_{side}"] = (
            reliability * df[f"attack_strength_{side}"] + (1.0 - reliability) * prior
        )
    df["attack_strength_diff"] = df["attack_strength_team_a"] - df["attack_strength_team_b"]
    return df


def calculate_defense_strength(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    # Lower conceded rates mean stronger defense. Keep the raw conceded rate as a
    # positive model feature because the regressor learns the direction.
    df["defense_strength_team_a"] = (
        0.6 * _num(df, "avg_goals_against_last_5_team_a_shrunk")
        + 0.4 * _num(df, "avg_goals_against_last_10_team_a_shrunk")
    )
    df["defense_strength_team_b"] = (
        0.6 * _num(df, "avg_goals_against_last_5_team_b_shrunk")
        + 0.4 * _num(df, "avg_goals_against_last_10_team_b_shrunk")
    )
    for side in ["team_a", "team_b"]:
        reliability = _goal_history_reliability(df, side)
        prior = _strength_defensive_weakness_prior(df, side)
        df[f"goal_history_reliability_{side}"] = reliability
        df[f"defensive_weakness_prior_{side}"] = prior
        df[f"defense_strength_{side}"] = (
            reliability * df[f"defense_strength_{side}"] + (1.0 - reliability) * prior
        )
    df["defense_strength_diff"] = df["defense_strength_team_a"] - df["defense_strength_team_b"]
    return df


def add_attack_defense_matchups(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["recent_attack_team_a"] = _num(df, "attack_strength_team_a")
    df["recent_attack_team_b"] = _num(df, "attack_strength_team_b")
    df["recent_defensive_weakness_team_a"] = _num(df, "defense_strength_team_a")
    df["recent_defensive_weakness_team_b"] = _num(df, "defense_strength_team_b")
    df["team_a_attack_vs_team_b_defense"] = (
        0.55 * df["recent_attack_team_a"] + 0.45 * df["recent_defensive_weakness_team_b"]
    )
    df["team_b_attack_vs_team_a_defense"] = (
        0.55 * df["recent_attack_team_b"] + 0.45 * df["recent_defensive_weakness_team_a"]
    )
    df["attack_defense_diff"] = (
        df["team_a_attack_vs_team_b_defense"] - df["team_b_attack_vs_team_a_defense"]
    )
    team_a_total = _num(df, "avg_total_goals_last_10_team_a")
    team_b_total = _num(df, "avg_total_goals_last_10_team_b")
    fallback_total = _num(df, "global_avg_total_goals").replace(0, 2.5)
    team_a_count = _num(df, "matches_last_10_team_a")
    team_b_count = _num(df, "matches_last_10_team_b")
    team_a_prior_total = df["attack_prior_team_a"] + df["defensive_weakness_prior_team_a"]
    team_b_prior_total = df["attack_prior_team_b"] + df["defensive_weakness_prior_team_b"]
    df["total_goal_environment"] = (
        0.30 * team_a_total.where(team_a_count > 0, team_a_prior_total).where(lambda s: s > 0, fallback_total)
        + 0.30 * team_b_total.where(team_b_count > 0, team_b_prior_total).where(lambda s: s > 0, fallback_total)
        + 0.10 * df["recent_attack_team_a"]
        + 0.10 * df["recent_attack_team_b"]
        + 0.10 * df["recent_defensive_weakness_team_a"]
        + 0.10 * df["recent_defensive_weakness_team_b"]
    )
    df["expected_total_goals_recent_form"] = df["total_goal_environment"]
    return df


def add_match_context_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    if "odds_implied_total_goals" not in df.columns:
        df["odds_implied_total_goals"] = 0.0
    else:
        df["odds_implied_total_goals"] = pd.to_numeric(df["odds_implied_total_goals"], errors="coerce").fillna(0.0)
    if "odds_over_under_2_5" not in df.columns:
        df["odds_over_under_2_5"] = 0.0
    else:
        df["odds_over_under_2_5"] = pd.to_numeric(df["odds_over_under_2_5"], errors="coerce").fillna(0.0)
    return df


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame.get(column, 0.0), errors="coerce").fillna(0.0)


def _shrunk_average(team_average: pd.Series, count: pd.Series, global_average: float) -> pd.Series:
    strength = config.GOAL_SHRINKAGE_STRENGTH
    return ((count * team_average) + (strength * global_average)) / (count + strength)


def _goal_history_reliability(frame: pd.DataFrame, side: str) -> pd.Series:
    count = _num(frame, f"matches_last_10_{side}")
    return (count / config.GOAL_HISTORY_FULL_RELIABILITY_MATCHES).clip(0.0, 1.0)


def _strength_attack_prior(frame: pd.DataFrame, side: str) -> pd.Series:
    elo = _num(frame, f"elo_{side}").replace(0, config.DEFAULT_ELO)
    fifa_rank = _num(frame, f"fifa_rank_{side}").replace(0, 100.0)
    elo_component = ((elo - config.DEFAULT_ELO) / 400.0 * config.GOAL_ELO_ATTACK_PRIOR_WEIGHT).clip(-0.45, 0.55)
    fifa_component = ((100.0 - fifa_rank) / 100.0 * config.GOAL_FIFA_ATTACK_PRIOR_WEIGHT).clip(-0.20, 0.20)
    return (1.25 + elo_component + fifa_component).clip(0.55, 2.25)


def _strength_defensive_weakness_prior(frame: pd.DataFrame, side: str) -> pd.Series:
    elo = _num(frame, f"elo_{side}").replace(0, config.DEFAULT_ELO)
    fifa_rank = _num(frame, f"fifa_rank_{side}").replace(0, 100.0)
    elo_component = ((elo - config.DEFAULT_ELO) / 400.0 * config.GOAL_ELO_DEFENSE_PRIOR_WEIGHT).clip(-0.40, 0.50)
    fifa_component = ((100.0 - fifa_rank) / 100.0 * config.GOAL_FIFA_DEFENSE_PRIOR_WEIGHT).clip(-0.16, 0.16)
    # Higher team strength should mean lower defensive weakness.
    return (1.25 - elo_component - fifa_component).clip(0.55, 2.20)


def _global_goal_averages(frame: pd.DataFrame) -> tuple[float, float, float]:
    if {"team_a_score", "team_b_score"}.issubset(frame.columns):
        goals_a = pd.to_numeric(frame["team_a_score"], errors="coerce")
        goals_b = pd.to_numeric(frame["team_b_score"], errors="coerce")
        goals_for = pd.concat([goals_a, goals_b]).dropna()
        if not goals_for.empty:
            avg_for = float(goals_for.mean())
            avg_total = float((goals_a + goals_b).dropna().mean())
            return avg_for, avg_for, avg_total
    return 1.25, 1.25, 2.50
