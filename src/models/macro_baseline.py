from __future__ import annotations

import numpy as np
import pandas as pd


def predict_macro_baseline(features: pd.DataFrame) -> np.ndarray:
    signal = (
        0.40 * features.get("hdi_diff", pd.Series(0, index=features.index)).fillna(0)
        + 0.00001 * features.get("gdp_per_capita_diff", pd.Series(0, index=features.index)).fillna(0)
        + 0.02 * features.get("log_population_diff", pd.Series(0, index=features.index)).fillna(0)
    ).to_numpy(dtype=float)
    p_draw = np.full(len(features), 0.28)
    p_a_non_draw = 1 / (1 + np.exp(-signal))
    p_a = (1 - p_draw) * p_a_non_draw
    p_b = (1 - p_draw) * (1 - p_a_non_draw)
    return np.column_stack([p_a, p_draw, p_b])
