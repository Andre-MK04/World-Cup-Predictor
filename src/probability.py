from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def apply_probability_safety_guard(
    probabilities: np.ndarray,
    features: pd.DataFrame | None = None,
    floor: float = config.PROBABILITY_FLOOR,
    ceiling: float = config.PROBABILITY_CEILING,
) -> np.ndarray:
    """Clip and renormalize probabilities to avoid impossible UI certainty.

    Calibration is the proper statistical fix for overconfident probabilities.
    This clipping is only a final display/output safety guard, not a replacement
    for calibration or better training data.
    """
    adjusted = _apply_football_signal_adjustment(probabilities.astype(float), features)
    prior = np.array(config.FOOTBALL_CLASS_PRIOR, dtype=float)
    prior = prior / prior.sum()
    blended = (
        (1.0 - config.PRIOR_BLEND_WEIGHT) * adjusted
        + config.PRIOR_BLEND_WEIGHT * prior
    )
    guarded = np.vstack(
        [
            _guard_probability_row(row, floor, _row_ceiling(index, ceiling, features))
            for index, row in enumerate(blended)
        ]
    )
    return guarded


def _apply_football_signal_adjustment(
    probabilities: np.ndarray,
    features: pd.DataFrame | None,
) -> np.ndarray:
    """Nudge calibrated probabilities with recent-form and head-to-head signals.

    This is intentionally conservative: the supervised model still carries the
    main prediction, while current form and direct opponent history get enough
    influence to avoid identical-looking match cards when the feature evidence
    clearly favors one country.
    """
    if features is None or features.empty:
        return renormalize_probabilities(probabilities)

    adjusted = probabilities.copy().astype(float)
    for index in range(min(len(adjusted), len(features))):
        row = features.iloc[index]
        signal = (
            0.28 * _feature_float(row, "weighted_form_diff_last_5")
            + 0.16 * _feature_float(row, "recent_form_diff_last_5")
            + 0.18 * _feature_float(row, "win_rate_diff_last_5")
            - 0.12 * _feature_float(row, "loss_rate_diff_last_5")
            + 0.35 * _feature_float(row, "h2h_points_per_match_diff_last_5")
            + 0.08 * _feature_float(row, "h2h_goal_diff_team_a_last_5")
            + 0.12 * _feature_float(row, "h2h_last_match_goal_diff_team_a")
        )
        signal = float(np.clip(signal, -1.25, 1.25))
        if abs(signal) < 0.05:
            continue

        team_a_multiplier = float(np.exp(0.45 * signal))
        team_b_multiplier = float(np.exp(-0.45 * signal))
        draw_multiplier = float(np.exp(-0.08 * abs(signal)))
        adjusted[index, 0] *= team_a_multiplier
        adjusted[index, 1] *= draw_multiplier
        adjusted[index, 2] *= team_b_multiplier

    return renormalize_probabilities(adjusted)


def _feature_float(row: pd.Series, column: str) -> float:
    value = row.get(column, 0.0)
    if pd.isna(value):
        return 0.0
    return float(value)


def calibrate_probabilities(probabilities: np.ndarray) -> np.ndarray:
    return renormalize_probabilities(probabilities)


def apply_probability_floor_ceiling(
    probabilities: np.ndarray,
    floor: float = config.PROBABILITY_FLOOR,
    ceiling: float = config.PROBABILITY_CEILING,
) -> np.ndarray:
    return np.clip(probabilities, floor, ceiling)


def renormalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    row_sums = probabilities.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return probabilities / row_sums


def confidence_label(confidence: float) -> str:
    if confidence < 0.45:
        return "Very uncertain"
    if confidence < 0.60:
        return "Moderate"
    if confidence < 0.75:
        return "Strong"
    return "Very strong"


def detect_overconfidence(predictions: pd.DataFrame) -> list[dict[str, object]]:
    return probability_sanity_checks(predictions)


def _guard_probability_row(row: np.ndarray, floor: float, ceiling: float) -> np.ndarray:
    values = np.clip(row.astype(float), floor, ceiling)
    values = values / values.sum()
    values = _apply_draw_floor(values)

    max_index = int(np.argmax(values))
    if values[max_index] > ceiling:
        other_indices = [index for index in range(len(values)) if index != max_index]
        values[max_index] = ceiling
        remainder = 1.0 - ceiling
        other_values = np.clip(values[other_indices], floor, None)
        other_total = other_values.sum()
        if other_total == 0:
            values[other_indices] = remainder / len(other_indices)
        else:
            values[other_indices] = remainder * (other_values / other_total)

    values = np.clip(values, floor, ceiling)
    return _apply_draw_floor(values / values.sum())


def _apply_draw_floor(values: np.ndarray) -> np.ndarray:
    draw_floor = max(config.DRAW_PROBABILITY_FLOOR, config.PROBABILITY_FLOOR)
    if len(values) < 3 or values[1] >= draw_floor:
        return values / values.sum()

    non_draw_indices = [0, 2]
    non_draw_total = float(values[non_draw_indices].sum())
    values = values.copy()
    values[1] = draw_floor
    remainder = 1.0 - draw_floor
    if non_draw_total <= 0:
        values[non_draw_indices] = remainder / 2.0
    else:
        values[non_draw_indices] = remainder * values[non_draw_indices] / non_draw_total
    return values / values.sum()


def _row_ceiling(index: int, default_ceiling: float, features: pd.DataFrame | None) -> float:
    if features is None or index >= len(features):
        return default_ceiling
    row = features.iloc[index]
    ceiling = default_ceiling
    if (
        float(row.get("elo_team_a", 0) or 0) >= config.ELITE_ELO_THRESHOLD
        and float(row.get("elo_team_b", 0) or 0) >= config.ELITE_ELO_THRESHOLD
    ):
        ceiling = min(ceiling, 0.70)
    if abs(float(row.get("elo_diff", 999) or 999)) < 50:
        ceiling = min(ceiling, 0.58)
    return ceiling


def probability_sanity_checks(
    predictions: pd.DataFrame,
    prediction_features: pd.DataFrame | None = None,
) -> list[dict[str, object]]:
    warnings: list[dict[str, object]] = []
    probability_columns = ["p_team_a_win", "p_draw", "p_team_b_win"]

    for _, row in predictions.iterrows():
        max_probability = float(row[probability_columns].max())
        min_probability = float(row[probability_columns].min())
        if max_probability > config.HIGH_CONFIDENCE_WARNING_THRESHOLD:
            warnings.append(
                {
                    "level": "warning",
                    "match_id": int(row["match_id"]),
                    "message": f"Probability above {config.HIGH_CONFIDENCE_WARNING_THRESHOLD:.0%}.",
                }
            )
        if min_probability < config.PROBABILITY_FLOOR:
            warnings.append(
                {
                    "level": "warning",
                    "match_id": int(row["match_id"]),
                    "message": f"Probability below {config.PROBABILITY_FLOOR:.0%}.",
                }
            )

    high_confidence_share = float(
        (predictions["confidence"] >= config.HIGH_CONFIDENCE_WARNING_THRESHOLD).mean()
    )
    if high_confidence_share > 0.05:
        warnings.append(
            {
                "level": "warning",
                "match_id": None,
                "message": f"{high_confidence_share:.1%} of matches are at or above 90% confidence.",
            }
        )

    average_draw_probability = float(predictions["p_draw"].mean())
    if average_draw_probability < 0.15:
        warnings.append(
            {
                "level": "warning",
                "match_id": None,
                "message": f"Average draw probability is low at {average_draw_probability:.1%}.",
            }
        )

    if prediction_features is not None and not prediction_features.empty:
        feature_lookup = prediction_features.set_index(prediction_features["match_id"].astype(int))
        for _, row in predictions.iterrows():
            match_id = int(row["match_id"])
            if match_id not in feature_lookup.index:
                continue
            feature_row = feature_lookup.loc[match_id]
            if isinstance(feature_row, pd.DataFrame):
                feature_row = feature_row.iloc[0]
            elite_match = (
                float(feature_row.get("elo_team_a", 0)) >= config.ELITE_ELO_THRESHOLD
                and float(feature_row.get("elo_team_b", 0)) >= config.ELITE_ELO_THRESHOLD
            )
            if elite_match and float(row["confidence"]) > 0.75:
                warnings.append(
                    {
                        "level": "warning",
                        "match_id": match_id,
                        "message": "High confidence for a two-elite-team matchup. Review calibration and features.",
                    }
                )
    return warnings
