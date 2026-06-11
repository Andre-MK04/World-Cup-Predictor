from __future__ import annotations

import numpy as np


def weighted_ensemble(probabilities: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    available = {name: probs for name, probs in probabilities.items() if probs is not None and name in weights}
    if not available:
        raise ValueError("No available probability models for ensemble.")
    total_weight = sum(weights[name] for name in available)
    ensemble = sum((weights[name] / total_weight) * probs for name, probs in available.items())
    return ensemble / ensemble.sum(axis=1, keepdims=True)
