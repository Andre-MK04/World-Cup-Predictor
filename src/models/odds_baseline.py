from __future__ import annotations

import numpy as np
import pandas as pd


def predict_odds_baseline(features: pd.DataFrame) -> np.ndarray | None:
    columns = ["odds_implied_prob_team_a", "odds_implied_prob_draw", "odds_implied_prob_team_b"]
    if not all(column in features.columns for column in columns):
        return None
    probs = features[columns].fillna(0).to_numpy(dtype=float)
    if np.allclose(probs.sum(axis=1), 0):
        return None
    missing = probs.sum(axis=1) == 0
    probs[missing] = np.array([0.39, 0.27, 0.34])
    return probs / probs.sum(axis=1, keepdims=True)
