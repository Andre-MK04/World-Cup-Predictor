from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error, mean_poisson_deviance

from src import config
from src.evaluation import _multiclass_brier_score


def evaluate_goal_model(
    y_true_goals_a: pd.Series,
    y_true_goals_b: pd.Series,
    expected_goals_a: np.ndarray,
    expected_goals_b: np.ndarray,
    result_probabilities: np.ndarray,
    y_true_results: pd.Series,
    model_name: str = "poisson_regression",
) -> dict[str, object]:
    predicted_score_a = np.rint(expected_goals_a).astype(int)
    predicted_score_b = np.rint(expected_goals_b).astype(int)
    predicted_results = [config.RESULT_LABELS[index] for index in np.argmax(result_probabilities, axis=1)]
    predicted_draws = np.array(predicted_results) == "draw"
    actual_draws = y_true_results.to_numpy() == "draw"
    sorted_labels = sorted(config.RESULT_LABELS)
    sorted_indices = [config.RESULT_LABELS.index(label) for label in sorted_labels]

    draw_true_positive = float(np.sum(predicted_draws & actual_draws))
    draw_recall = draw_true_positive / max(float(np.sum(actual_draws)), 1.0)
    draw_precision = draw_true_positive / max(float(np.sum(predicted_draws)), 1.0)

    return {
        "goal_model": model_name,
        "mae_team_a_goals": float(mean_absolute_error(y_true_goals_a, expected_goals_a)),
        "mae_team_b_goals": float(mean_absolute_error(y_true_goals_b, expected_goals_b)),
        "mse_team_a_goals": float(mean_squared_error(y_true_goals_a, expected_goals_a)),
        "mse_team_b_goals": float(mean_squared_error(y_true_goals_b, expected_goals_b)),
        "poisson_deviance_team_a": _safe_poisson_deviance(y_true_goals_a, expected_goals_a),
        "poisson_deviance_team_b": _safe_poisson_deviance(y_true_goals_b, expected_goals_b),
        "exact_score_accuracy": float(np.mean((predicted_score_a == y_true_goals_a.to_numpy()) & (predicted_score_b == y_true_goals_b.to_numpy()))),
        "result_accuracy_from_poisson": float(np.mean(np.array(predicted_results) == y_true_results.to_numpy())),
        "draw_recall": float(draw_recall),
        "draw_precision": float(draw_precision),
        "draw_calibration": _draw_calibration(result_probabilities[:, config.RESULT_LABELS.index("draw")], actual_draws),
        "average_predicted_draw_probability": float(result_probabilities[:, config.RESULT_LABELS.index("draw")].mean()),
        "result_log_loss": float(log_loss(y_true_results, result_probabilities[:, sorted_indices], labels=sorted_labels)),
        "result_brier_score": float(_multiclass_brier_score(y_true_results, result_probabilities, config.RESULT_LABELS)),
    }


def compare_result_models(
    y_true: pd.Series,
    logistic_probabilities: np.ndarray,
    poisson_probabilities: np.ndarray,
    ensemble_probabilities: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for model_name, probabilities in [
        ("logistic", logistic_probabilities),
        ("poisson_goals", poisson_probabilities),
        ("ensemble", ensemble_probabilities),
    ]:
        predictions = np.array([config.RESULT_LABELS[index] for index in np.argmax(probabilities, axis=1)])
        actual_draws = y_true.to_numpy() == "draw"
        predicted_draws = predictions == "draw"
        true_positive_draws = float(np.sum(actual_draws & predicted_draws))
        sorted_labels = sorted(config.RESULT_LABELS)
        sorted_indices = [config.RESULT_LABELS.index(label) for label in sorted_labels]
        rows.append(
            {
                "model_name": model_name,
                "result_accuracy": float(np.mean(predictions == y_true.to_numpy())),
                "result_log_loss": float(log_loss(y_true, probabilities[:, sorted_indices], labels=sorted_labels)),
                "result_brier_score": float(_multiclass_brier_score(y_true, probabilities, config.RESULT_LABELS)),
                "draw_recall": float(true_positive_draws / max(float(np.sum(actual_draws)), 1.0)),
                "draw_precision": float(true_positive_draws / max(float(np.sum(predicted_draws)), 1.0)),
                "average_draw_probability": float(probabilities[:, config.RESULT_LABELS.index("draw")].mean()),
            }
        )
    return rows


def _safe_poisson_deviance(y_true: pd.Series, y_pred: np.ndarray) -> float:
    clipped = np.clip(y_pred, config.EXPECTED_GOALS_MIN, config.EXPECTED_GOALS_MAX)
    try:
        return float(mean_poisson_deviance(y_true, clipped))
    except ValueError:
        return float("nan")


def _draw_calibration(draw_probabilities: np.ndarray, actual_draws: np.ndarray) -> list[dict[str, object]]:
    rows = []
    bins = np.linspace(0.0, 0.5, 6)
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (draw_probabilities >= lower) & (draw_probabilities < upper if upper < 0.5 else draw_probabilities <= upper)
        if not mask.any():
            continue
        rows.append(
            {
                "probability_lower": float(lower),
                "probability_upper": float(upper),
                "count": int(mask.sum()),
                "mean_draw_probability": float(draw_probabilities[mask].mean()),
                "actual_draw_rate": float(actual_draws[mask].mean()),
            }
        )
    return rows
