from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from src import config
from src.goals.goal_evaluation import evaluate_goal_model
from src.goals.goal_features import prepare_goal_features
from src.goals.score_matrix import ScorelineSummary, score_matrix_sanity_checks, summarize_score_matrix
from src.goals.team_opponent_dataset import (
    TEAM_GOAL_FEATURE_COLUMNS,
    build_team_opponent_goal_rows,
    predict_team_goal_expectations,
    train_team_goal_model,
)


@dataclass
class TrainedPoissonGoalModel:
    model: object
    feature_columns: list[str]
    model_name: str
    metrics: dict[str, object]


def train_poisson_goal_model(goal_frame: pd.DataFrame) -> TrainedPoissonGoalModel:
    train_df, test_df = _chronological_goal_split(goal_frame)
    team_goal_rows = build_team_opponent_goal_rows(train_df).dropna(subset=["goals_for"])
    model = train_team_goal_model(team_goal_rows)

    expected_a, expected_b = predict_expected_goals_from_models(
        model,
        test_df,
    )
    poisson_probs, _ = predict_scoreline_probabilities_from_expected(expected_a, expected_b)
    metrics = evaluate_goal_model(
        test_df["goals_team_a"],
        test_df["goals_team_b"],
        expected_a,
        expected_b,
        poisson_probs,
        test_df["result"],
        model_name="poisson_regression",
    )
    metrics["train_rows"] = int(len(train_df))
    metrics["test_rows"] = int(len(test_df))
    metrics["team_goal_feature_columns"] = TEAM_GOAL_FEATURE_COLUMNS
    metrics["score_matrix_max_goals"] = config.SCORE_MATRIX_MAX_GOALS
    metrics["expected_goals_bounds"] = {
        "minimum": config.ADJUSTED_EXPECTED_GOALS_MIN,
        "maximum": config.ADJUSTED_EXPECTED_GOALS_MAX,
    }
    metrics["score_matrix_warnings"] = score_matrix_sanity_checks(
        [summarize_score_matrix(a, b) for a, b in zip(expected_a, expected_b)]
    )

    return TrainedPoissonGoalModel(
        model=model,
        feature_columns=TEAM_GOAL_FEATURE_COLUMNS,
        model_name="poisson_regression",
        metrics=metrics,
    )


def predict_goal_outputs(
    trained_model: TrainedPoissonGoalModel,
    feature_frame: pd.DataFrame,
) -> pd.DataFrame:
    goal_features = prepare_goal_features(feature_frame)
    expected_a, expected_b = predict_expected_goals_from_models(
        trained_model.model,
        goal_features,
    )
    _, _, diagnostics = predict_team_goal_expectations(trained_model.model, goal_features)
    probabilities, summaries = predict_scoreline_probabilities_from_expected(expected_a, expected_b)
    output = pd.DataFrame(
        {
            "expected_goals_team_a_raw": diagnostics["expected_goals_team_a_raw"],
            "expected_goals_team_b_raw": diagnostics["expected_goals_team_b_raw"],
            "expected_goals_team_a_adjusted": expected_a,
            "expected_goals_team_b_adjusted": expected_b,
            "expected_goals_team_a": expected_a,
            "expected_goals_team_b": expected_b,
            "recent_attack_team_a": diagnostics["recent_attack_team_a"],
            "recent_attack_team_b": diagnostics["recent_attack_team_b"],
            "recent_defensive_weakness_team_a": diagnostics["recent_defensive_weakness_team_a"],
            "recent_defensive_weakness_team_b": diagnostics["recent_defensive_weakness_team_b"],
            "team_a_attack_vs_team_b_defense": diagnostics["team_a_attack_vs_team_b_defense"],
            "team_b_attack_vs_team_a_defense": diagnostics["team_b_attack_vs_team_a_defense"],
            "p_team_a_win_poisson": probabilities[:, 0],
            "p_draw_poisson": probabilities[:, 1],
            "p_team_b_win_poisson": probabilities[:, 2],
            "most_likely_score": [summary.most_likely_score for summary in summaries],
            "most_likely_single_scoreline": [summary.most_likely_score for summary in summaries],
            "most_likely_scoreline_probability": [
                float(summary.top_scorelines[0]["probability"]) for summary in summaries
            ],
            "top_5_scorelines": [summary.top_scorelines for summary in summaries],
            "expected_total_goals": [summary.expected_total_goals for summary in summaries],
            "over_2_5_probability": [summary.over_2_5_goals_probability for summary in summaries],
            "under_2_5_probability": [summary.under_2_5_goals_probability for summary in summaries],
            "both_teams_to_score_probability": [
                summary.both_teams_to_score_probability for summary in summaries
            ],
            "p_over_2_5_goals": [summary.over_2_5_goals_probability for summary in summaries],
            "p_under_2_5_goals": [summary.under_2_5_goals_probability for summary in summaries],
            "p_both_teams_to_score": [
                summary.both_teams_to_score_probability for summary in summaries
            ],
        }
    )
    return output


def predict_expected_goals_from_models(
    model: object,
    feature_frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    prepared = prepare_goal_features(feature_frame)
    expected_a, expected_b, _ = predict_team_goal_expectations(model, prepared)
    return _clamp_expected_goals(expected_a), _clamp_expected_goals(expected_b)


def predict_scoreline_probabilities_from_expected(
    expected_a: np.ndarray,
    expected_b: np.ndarray,
) -> tuple[np.ndarray, list[ScorelineSummary]]:
    summaries = [summarize_score_matrix(a, b) for a, b in zip(expected_a, expected_b)]
    probabilities = np.array(
        [[summary.p_team_a_win, summary.p_draw, summary.p_team_b_win] for summary in summaries],
        dtype=float,
    )
    return probabilities / probabilities.sum(axis=1, keepdims=True), summaries


def save_poisson_goal_model(trained_model: TrainedPoissonGoalModel) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": trained_model.model,
            "feature_columns": trained_model.feature_columns,
            "model_name": trained_model.model_name,
        },
        config.POISSON_GOAL_MODEL_PATH,
    )


def _chronological_goal_split(goal_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = goal_frame.dropna(subset=["goals_team_a", "goals_team_b"]).sort_values("date").reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Need at least 10 completed matches to train and evaluate the goal model.")
    split_index = max(1, int(len(df) * (1 - config.TEST_SIZE)))
    split_index = min(split_index, len(df) - 1)
    return df.iloc[:split_index].copy(), df.iloc[split_index:].copy()


def _clamp_expected_goals(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values, nan=1.2, posinf=config.EXPECTED_GOALS_MAX, neginf=config.EXPECTED_GOALS_MIN)
    return np.clip(values, config.ADJUSTED_EXPECTED_GOALS_MIN, config.ADJUSTED_EXPECTED_GOALS_MAX)
