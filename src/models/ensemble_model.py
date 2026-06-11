from __future__ import annotations

import numpy as np

from src import config


def combine_logistic_poisson_probabilities(
    logistic_probabilities: np.ndarray,
    poisson_probabilities: np.ndarray,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    model_weights = weights or config.MODEL_WEIGHTS
    logistic_weight = float(model_weights.get("logistic", 0.60))
    poisson_weight = float(model_weights.get("poisson_goals", 0.40))
    total = logistic_weight + poisson_weight
    if total <= 0:
        raise ValueError("Ensemble weights must sum to a positive value.")

    combined = (logistic_weight / total) * logistic_probabilities + (poisson_weight / total) * poisson_probabilities
    row_sums = combined.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return combined / row_sums
