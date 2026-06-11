from __future__ import annotations

import numpy as np
import pandas as pd


def predict_elo_baseline(features: pd.DataFrame) -> np.ndarray:
    diff = features["elo_diff"].fillna(0).to_numpy(dtype=float)
    p_draw = np.clip(0.28 - np.abs(diff) / 3000, 0.16, 0.30)
    p_a_non_draw = 1 / (1 + 10 ** (-diff / 400))
    p_a = (1 - p_draw) * p_a_non_draw
    p_b = (1 - p_draw) * (1 - p_a_non_draw)
    return np.column_stack([p_a, p_draw, p_b])
