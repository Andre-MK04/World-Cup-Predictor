from __future__ import annotations

import numpy as np


def apply_dixon_coles_adjustment(
    matrix: np.ndarray,
    expected_goals_a: float,
    expected_goals_b: float,
    rho: float,
) -> np.ndarray:
    adjusted = matrix.copy().astype(float)
    if adjusted.shape[0] < 2 or adjusted.shape[1] < 2:
        return adjusted / adjusted.sum()

    # Standard low-score interaction terms. Negative rho generally increases
    # 0-0/1-1 and reduces 1-0/0-1, so keep this disabled unless validation says
    # it helps because this project already watches for 1-1 overprediction.
    adjusted[0, 0] *= max(0.01, 1.0 - expected_goals_a * expected_goals_b * rho)
    adjusted[0, 1] *= max(0.01, 1.0 + expected_goals_a * rho)
    adjusted[1, 0] *= max(0.01, 1.0 + expected_goals_b * rho)
    adjusted[1, 1] *= max(0.01, 1.0 - rho)
    total = adjusted.sum()
    if total <= 0:
        return matrix / matrix.sum()
    return adjusted / total
