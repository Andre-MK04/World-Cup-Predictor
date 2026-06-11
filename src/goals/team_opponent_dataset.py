from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.goals.goal_features import prepare_goal_features


TEAM_GOAL_FEATURE_COLUMNS = [
    "team_elo",
    "opponent_elo",
    "elo_diff",
    "team_fifa_rank",
    "opponent_fifa_rank",
    "fifa_rank_diff",
    "team_recent_attack",
    "opponent_recent_attack",
    "team_recent_defensive_weakness",
    "opponent_recent_defensive_weakness",
    "team_attack_vs_opponent_defense",
    "opponent_attack_vs_team_defense",
    "attack_defense_diff",
    "team_scored_2plus_rate_last_10",
    "team_scored_3plus_rate_last_10",
    "team_failed_to_score_rate_last_10",
    "opponent_clean_sheet_rate_last_10",
    "opponent_conceded_2plus_rate_last_10",
    "opponent_conceded_3plus_rate_last_10",
    "total_goal_environment",
    "expected_total_goals_recent_form",
    "is_neutral_venue",
    "is_host_team",
    "is_host_opponent",
    "host_advantage",
    "tournament_importance",
    "knockout_match",
    "group_stage_match",
    "team_rest_days",
    "opponent_rest_days",
    "rest_days_diff",
]


def build_team_opponent_goal_rows(goal_frame: pd.DataFrame) -> pd.DataFrame:
    frame = prepare_goal_features(goal_frame).reset_index(drop=True)
    rows = []
    for _, match in frame.iterrows():
        rows.append(_perspective_row(match, "team_a"))
        rows.append(_perspective_row(match, "team_b"))
    result = pd.DataFrame(rows)
    for column in TEAM_GOAL_FEATURE_COLUMNS:
        if column not in result.columns:
            result[column] = 0.0
    return result


def train_team_goal_model(team_goal_rows: pd.DataFrame) -> Pipeline:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                PoissonRegressor(
                    alpha=1.2,
                    max_iter=1500,
                ),
            ),
        ]
    )
    model.fit(team_goal_rows[TEAM_GOAL_FEATURE_COLUMNS], team_goal_rows["goals_for"])
    return model


def predict_team_goal_expectations(
    model: Pipeline,
    feature_frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    frame = prepare_goal_features(feature_frame).reset_index(drop=True)
    rows_a = pd.DataFrame([_perspective_row(match, "team_a") for _, match in frame.iterrows()])
    rows_b = pd.DataFrame([_perspective_row(match, "team_b") for _, match in frame.iterrows()])
    for column in TEAM_GOAL_FEATURE_COLUMNS:
        if column not in rows_a.columns:
            rows_a[column] = 0.0
        if column not in rows_b.columns:
            rows_b[column] = 0.0
    raw_a = np.asarray(model.predict(rows_a[TEAM_GOAL_FEATURE_COLUMNS]), dtype=float)
    raw_b = np.asarray(model.predict(rows_b[TEAM_GOAL_FEATURE_COLUMNS]), dtype=float)
    diagnostics = pd.DataFrame(
        {
            "expected_goals_team_a_raw": raw_a,
            "expected_goals_team_b_raw": raw_b,
            "recent_attack_team_a": frame["recent_attack_team_a"],
            "recent_attack_team_b": frame["recent_attack_team_b"],
            "recent_defensive_weakness_team_a": frame["recent_defensive_weakness_team_a"],
            "recent_defensive_weakness_team_b": frame["recent_defensive_weakness_team_b"],
            "team_a_attack_vs_team_b_defense": frame["team_a_attack_vs_team_b_defense"],
            "team_b_attack_vs_team_a_defense": frame["team_b_attack_vs_team_a_defense"],
            "total_goal_environment": frame["total_goal_environment"],
            "expected_total_goals_recent_form": frame["expected_total_goals_recent_form"],
            "elo_diff": frame["elo_diff"],
        }
    )
    adjusted_a, adjusted_b = _adjust_expected_goals(raw_a, raw_b, diagnostics)
    return adjusted_a, adjusted_b, diagnostics


def _perspective_row(match: pd.Series, side: str) -> dict[str, object]:
    if side == "team_a":
        team_side = "team_a"
        opponent_side = "team_b"
        sign = 1.0
    else:
        team_side = "team_b"
        opponent_side = "team_a"
        sign = -1.0

    goals_for = match.get(f"{team_side}_score", np.nan)
    goals_against = match.get(f"{opponent_side}_score", np.nan)
    return {
        "match_id": match.get("match_id", np.nan),
        "date": match.get("date"),
        "team": match.get(team_side, ""),
        "opponent": match.get(opponent_side, ""),
        "goals_for": goals_for,
        "goals_against": goals_against,
        "team_elo": match.get(f"elo_{team_side}", config.DEFAULT_ELO),
        "opponent_elo": match.get(f"elo_{opponent_side}", config.DEFAULT_ELO),
        "elo_diff": sign * float(match.get("elo_diff", 0.0) or 0.0),
        "team_fifa_rank": match.get(f"fifa_rank_{team_side}", 100.0),
        "opponent_fifa_rank": match.get(f"fifa_rank_{opponent_side}", 100.0),
        "fifa_rank_diff": sign * float(match.get("fifa_rank_diff", 0.0) or 0.0),
        "team_recent_attack": match.get(f"recent_attack_{team_side}", 1.25),
        "opponent_recent_attack": match.get(f"recent_attack_{opponent_side}", 1.25),
        "team_recent_defensive_weakness": match.get(f"recent_defensive_weakness_{team_side}", 1.25),
        "opponent_recent_defensive_weakness": match.get(f"recent_defensive_weakness_{opponent_side}", 1.25),
        "team_attack_vs_opponent_defense": match.get(f"{team_side}_attack_vs_{opponent_side}_defense", 1.25),
        "opponent_attack_vs_team_defense": match.get(f"{opponent_side}_attack_vs_{team_side}_defense", 1.25),
        "attack_defense_diff": sign * float(match.get("attack_defense_diff", 0.0) or 0.0),
        "team_scored_2plus_rate_last_10": match.get(f"scored_2plus_rate_last_10_{team_side}", 0.0),
        "team_scored_3plus_rate_last_10": match.get(f"scored_3plus_rate_last_10_{team_side}", 0.0),
        "team_failed_to_score_rate_last_10": match.get(f"failed_to_score_rate_last_10_{team_side}", 0.0),
        "opponent_clean_sheet_rate_last_10": match.get(f"clean_sheet_rate_last_10_{opponent_side}", 0.0),
        "opponent_conceded_2plus_rate_last_10": match.get(f"conceded_2plus_rate_last_10_{opponent_side}", 0.0),
        "opponent_conceded_3plus_rate_last_10": match.get(f"conceded_3plus_rate_last_10_{opponent_side}", 0.0),
        "total_goal_environment": match.get("total_goal_environment", 2.5),
        "expected_total_goals_recent_form": match.get("expected_total_goals_recent_form", 2.5),
        "is_neutral_venue": match.get("is_neutral_venue", 1.0),
        "is_host_team": match.get(f"is_host_{team_side}", 0.0),
        "is_host_opponent": match.get(f"is_host_{opponent_side}", 0.0),
        "host_advantage": match.get(f"is_host_{team_side}", 0.0) - match.get(f"is_host_{opponent_side}", 0.0),
        "tournament_importance": match.get("tournament_importance", 2.0),
        "knockout_match": match.get("knockout_match", 0.0),
        "group_stage_match": match.get("group_stage_match", 0.0),
        "team_rest_days": match.get(f"rest_days_{team_side}", np.nan),
        "opponent_rest_days": match.get(f"rest_days_{opponent_side}", np.nan),
        "rest_days_diff": sign * float(match.get("rest_days_diff", 0.0) or 0.0),
    }


def _adjust_expected_goals(
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    diagnostics: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    recent_a = diagnostics["team_a_attack_vs_team_b_defense"].to_numpy(dtype=float)
    recent_b = diagnostics["team_b_attack_vs_team_a_defense"].to_numpy(dtype=float)
    elo_diff = diagnostics["elo_diff"].to_numpy(dtype=float)
    elo_shift = np.clip(elo_diff / 400.0 * 0.50, -0.65, 0.65)
    recent_gap = recent_a - recent_b
    adjusted_a = (
        config.GOAL_MODEL_BASE_WEIGHT * raw_a
        + config.RECENT_GOAL_XG_WEIGHT * recent_a
        + elo_shift
        + 0.12 * recent_gap
    )
    adjusted_b = (
        config.GOAL_MODEL_BASE_WEIGHT * raw_b
        + config.RECENT_GOAL_XG_WEIGHT * recent_b
        - elo_shift
        - 0.12 * recent_gap
    )
    adjusted_a = np.clip(adjusted_a, config.ADJUSTED_EXPECTED_GOALS_MIN, config.ADJUSTED_EXPECTED_GOALS_MAX)
    adjusted_b = np.clip(adjusted_b, config.ADJUSTED_EXPECTED_GOALS_MIN, config.ADJUSTED_EXPECTED_GOALS_MAX)

    model_total = adjusted_a + adjusted_b
    recent_total = diagnostics["expected_total_goals_recent_form"].to_numpy(dtype=float)
    mismatch_total_lift = np.clip(np.abs(elo_diff) / 400.0 * 0.18, 0.0, 0.35)
    attack_total_lift = np.clip(np.maximum(recent_a, recent_b) - 1.35, 0.0, 0.40) * 0.25
    final_total = (
        config.TOTAL_GOALS_MODEL_WEIGHT * model_total
        + config.TOTAL_GOALS_RECENT_WEIGHT * recent_total
        + mismatch_total_lift
        + attack_total_lift
    )
    final_total = np.clip(final_total, 1.45, 4.35)
    shares = adjusted_a / np.maximum(model_total, 0.01)
    adjusted_a = final_total * shares
    adjusted_b = final_total * (1.0 - shares)
    return (
        np.clip(adjusted_a, config.ADJUSTED_EXPECTED_GOALS_MIN, config.ADJUSTED_EXPECTED_GOALS_MAX),
        np.clip(adjusted_b, config.ADJUSTED_EXPECTED_GOALS_MIN, config.ADJUSTED_EXPECTED_GOALS_MAX),
    )
