from __future__ import annotations

import numpy as np
import pandas as pd


def predict_fifa_baseline(features: pd.DataFrame) -> np.ndarray:
    diff = features.get("fifa_rank_diff", pd.Series(0, index=features.index)).fillna(0).to_numpy(dtype=float)
    # Lower rank is better, so positive rank diff favors team B.
    strength_diff = -diff
    p_draw = np.clip(0.27 - np.abs(strength_diff) / 800, 0.18, 0.30)
    p_a_non_draw = 1 / (1 + np.exp(-strength_diff / 25))
    p_a = (1 - p_draw) * p_a_non_draw
    p_b = (1 - p_draw) * (1 - p_a_non_draw)
    return np.column_stack([p_a, p_draw, p_b])
