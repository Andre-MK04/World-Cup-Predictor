from __future__ import annotations

import numpy as np
import pandas as pd
import warnings
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
)

from src import config


def evaluate_probabilities(
    y_true: pd.Series,
    probabilities: np.ndarray,
    class_order: list[str],
    model_name: str = "calibrated_logistic",
    baseline_probabilities: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    predicted = [class_order[index] for index in np.argmax(probabilities, axis=1)]
    sorted_labels = sorted(class_order)
    sorted_indices = [class_order.index(label) for label in sorted_labels]
    brier = _multiclass_brier_score(y_true, probabilities, class_order)
    calibration_curve = _confidence_calibration(y_true, probabilities, class_order)
    metrics: dict[str, object] = {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(_balanced_accuracy(y_true, predicted)),
        "top_2_accuracy": float(_top_k_accuracy(y_true, probabilities, class_order, k=2)),
        "log_loss": float(log_loss(y_true, probabilities[:, sorted_indices], labels=sorted_labels)),
        "brier_score": float(brier),
        "multiclass_brier_score": float(brier),
        "calibration_error": float(_expected_calibration_error(y_true, probabilities, class_order)),
        "calibration": calibration_curve,
        "confusion_matrix": _confusion_matrix(y_true, predicted, class_order),
        "class_distribution": _class_distribution(y_true, predicted, class_order),
        "class_order": class_order,
        "random_baseline_accuracy": 1 / len(class_order),
        "notes": [
            "Accuracy alone is not enough for football prediction.",
            "Probabilistic quality should be judged mainly by log loss, Brier score and calibration.",
        ],
    }

    baselines = baseline_probabilities or {}
    baseline_metrics: dict[str, object] = {}
    for name, baseline_probs in baselines.items():
        baseline_pred = [class_order[index] for index in np.argmax(baseline_probs, axis=1)]
        baseline_metrics[name] = {
            "accuracy": float(accuracy_score(y_true, baseline_pred)),
            "balanced_accuracy": float(_balanced_accuracy(y_true, baseline_pred)),
            "top_2_accuracy": float(_top_k_accuracy(y_true, baseline_probs, class_order, k=2)),
            "log_loss": float(log_loss(y_true, baseline_probs[:, sorted_indices], labels=sorted_labels)),
            "brier_score": float(_multiclass_brier_score(y_true, baseline_probs, class_order)),
            "calibration_error": float(_expected_calibration_error(y_true, baseline_probs, class_order)),
        }
    metrics["baselines"] = baseline_metrics
    metrics["elo_baseline_accuracy"] = baseline_metrics.get("elo", {}).get("accuracy")
    metrics["fifa_ranking_baseline_accuracy"] = baseline_metrics.get("fifa", {}).get("accuracy")
    metrics["bookmaker_odds_baseline_accuracy"] = baseline_metrics.get("odds", {}).get("accuracy")
    return metrics


def _top_k_accuracy(
    y_true: pd.Series,
    probabilities: np.ndarray,
    class_order: list[str],
    k: int,
) -> float:
    top_indices = np.argsort(probabilities, axis=1)[:, -k:]
    truth = np.array([class_order.index(label) for label in y_true])
    return float(np.mean([truth[index] in top_indices[index] for index in range(len(truth))]))


def _balanced_accuracy(y_true: pd.Series, predicted: list[str]) -> float:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        return float(balanced_accuracy_score(y_true, predicted))


def _multiclass_brier_score(
    y_true: pd.Series,
    probabilities: np.ndarray,
    class_order: list[str],
) -> float:
    encoded = np.zeros_like(probabilities)
    class_to_index = {label: index for index, label in enumerate(class_order)}
    for row_index, label in enumerate(y_true):
        encoded[row_index, class_to_index[label]] = 1.0
    return float(np.mean(np.sum((probabilities - encoded) ** 2, axis=1)))


def _expected_calibration_error(
    y_true: pd.Series,
    probabilities: np.ndarray,
    class_order: list[str],
    bins: int = 10,
) -> float:
    curve = _confidence_calibration(y_true, probabilities, class_order, bins=bins)
    total = sum(row["count"] for row in curve)
    if total == 0:
        return 0.0
    return float(
        sum(
            (row["count"] / total) * abs(row["mean_confidence"] - row["empirical_accuracy"])
            for row in curve
        )
    )


def _confidence_calibration(
    y_true: pd.Series,
    probabilities: np.ndarray,
    class_order: list[str],
    bins: int = 5,
) -> list[dict[str, float]]:
    confidences = probabilities.max(axis=1)
    predictions = np.array([class_order[index] for index in np.argmax(probabilities, axis=1)])
    correct = predictions == y_true.to_numpy()

    calibration_rows = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidences >= lower) & (confidences < upper if upper < 1 else confidences <= upper)
        if not mask.any():
            continue
        calibration_rows.append(
            {
                "confidence_lower": float(lower),
                "confidence_upper": float(upper),
                "count": int(mask.sum()),
                "mean_confidence": float(confidences[mask].mean()),
                "empirical_accuracy": float(correct[mask].mean()),
            }
        )
    return calibration_rows


def _confusion_matrix(
    y_true: pd.Series,
    predicted: list[str],
    class_order: list[str],
) -> dict[str, object]:
    matrix = confusion_matrix(y_true, predicted, labels=class_order)
    return {"labels": class_order, "matrix": matrix.astype(int).tolist()}


def _class_distribution(
    y_true: pd.Series,
    predicted: list[str],
    class_order: list[str],
) -> dict[str, dict[str, float]]:
    actual = y_true.value_counts(normalize=True).to_dict()
    pred = pd.Series(predicted).value_counts(normalize=True).to_dict()
    return {
        label: {
            "actual": float(actual.get(label, 0.0)),
            "predicted": float(pred.get(label, 0.0)),
        }
        for label in class_order
    }
