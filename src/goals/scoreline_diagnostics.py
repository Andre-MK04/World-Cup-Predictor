from __future__ import annotations

import ast
from collections import Counter

import numpy as np
import pandas as pd


LOW_SCORE_SET = {"1-1", "1-0", "0-1", "0-0"}


def analyze_scoreline_distribution(predictions: pd.DataFrame) -> dict[str, object]:
    frame = predictions.copy()
    most_likely = frame["most_likely_single_scoreline"] if "most_likely_single_scoreline" in frame.columns else frame["most_likely_score"]
    counts = most_likely.value_counts()
    expected_total = pd.to_numeric(frame["expected_total_goals"], errors="coerce")
    over25 = pd.to_numeric(frame["over_2_5_probability"], errors="coerce")
    diagnostics = {
        "expected_goals_team_a_distribution": _series_distribution(frame["expected_goals_team_a_adjusted" if "expected_goals_team_a_adjusted" in frame.columns else "expected_goals_team_a"]),
        "expected_goals_team_b_distribution": _series_distribution(frame["expected_goals_team_b_adjusted" if "expected_goals_team_b_adjusted" in frame.columns else "expected_goals_team_b"]),
        "average_expected_goals_team_a": float(pd.to_numeric(frame["expected_goals_team_a"], errors="coerce").mean()),
        "average_expected_goals_team_b": float(pd.to_numeric(frame["expected_goals_team_b"], errors="coerce").mean()),
        "average_expected_total_goals": float(expected_total.mean()),
        "expected_total_goals_std": float(expected_total.std()),
        "most_common_predicted_scorelines": counts.head(10).to_dict(),
        "percentage_1_1_top_scoreline": _score_share(most_likely, "1-1"),
        "percentage_1_0_top_scoreline": _score_share(most_likely, "1-0"),
        "percentage_0_1_top_scoreline": _score_share(most_likely, "0-1"),
        "percentage_0_0_top_scoreline": _score_share(most_likely, "0-0"),
        "average_draw_probability": float(pd.to_numeric(frame["p_draw_poisson"], errors="coerce").mean()),
        "average_over_2_5_probability": float(over25.mean()),
        "correlation_expected_total_goals_over_2_5": float(expected_total.corr(over25)),
        "suspicious_favorite_draw_scorelines": _favorite_draw_scorelines(frame),
        "suspicious_under_over_contradictions": detect_under_over_contradictions(frame),
    }
    diagnostics["warnings"] = detect_scoreline_collapse(frame) + detect_draw_overprediction(frame)
    return diagnostics


def detect_scoreline_collapse(predictions: pd.DataFrame) -> list[dict[str, object]]:
    most_likely = predictions["most_likely_single_scoreline"] if "most_likely_single_scoreline" in predictions.columns else predictions["most_likely_score"]
    warnings = []
    one_one_share = _score_share(most_likely, "1-1")
    low_score_share = float(most_likely.isin(LOW_SCORE_SET).mean())
    total_std = float(pd.to_numeric(predictions["expected_total_goals"], errors="coerce").std())
    if one_one_share > 0.25:
        warnings.append({"code": "too_many_1_1_predictions", "level": "warning", "share": one_one_share})
    if low_score_share > 0.60:
        warnings.append({"code": "low_score_topline_collapse", "level": "warning", "share": low_score_share})
    if total_std < 0.20:
        warnings.append({"code": "expected_goals_too_uniform", "level": "warning", "std": total_std})
    return warnings


def detect_draw_overprediction(predictions: pd.DataFrame) -> list[dict[str, object]]:
    average_draw = float(pd.to_numeric(predictions["p_draw_poisson"], errors="coerce").mean())
    if average_draw > 0.32:
        return [{"code": "too_many_draws", "level": "warning", "average_draw_probability": average_draw}]
    return []


def detect_under_over_contradictions(predictions: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for _, row in predictions.iterrows():
        top = _top_scorelines(row.get("top_5_scorelines", []))[:3]
        if not top:
            continue
        top_under = all(_score_total(str(item["score"])) <= 2 for item in top)
        if float(row.get("over_2_5_probability", 0.0) or 0.0) > 0.50 and top_under:
            rows.append(_match_payload(row, "over_under_display_confusion"))
    return rows


def scoreline_warnings_for_match(row: pd.Series) -> list[str]:
    warnings = []
    score = str(row.get("most_likely_single_scoreline", row.get("most_likely_score", "")))
    favorite_edge = abs(float(row.get("p_team_a_win_poisson", 0.0)) - float(row.get("p_team_b_win_poisson", 0.0)))
    if score == "1-1" and favorite_edge > 0.15:
        warnings.append("favorite_still_gets_draw_top_scoreline")
    top = _top_scorelines(row.get("top_5_scorelines", []))[:3]
    if float(row.get("over_2_5_probability", 0.0) or 0.0) > 0.50 and top and all(
        _score_total(str(item["score"])) <= 2 for item in top
    ):
        warnings.append("over_under_display_confusion")
    return warnings


def _favorite_draw_scorelines(frame: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for _, row in frame.iterrows():
        score = str(row.get("most_likely_single_scoreline", row.get("most_likely_score", "")))
        edge = abs(float(row.get("p_team_a_win_poisson", 0.0)) - float(row.get("p_team_b_win_poisson", 0.0)))
        if score == "1-1" and edge > 0.15:
            rows.append(_match_payload(row, "favorite_still_gets_draw_top_scoreline"))
    return rows


def _match_payload(row: pd.Series, code: str) -> dict[str, object]:
    return {
        "code": code,
        "match_id": int(row.get("match_id", 0)),
        "team_a": str(row.get("team_a", "")),
        "team_b": str(row.get("team_b", "")),
        "most_likely_scoreline": str(row.get("most_likely_single_scoreline", row.get("most_likely_score", ""))),
        "p_team_a_win_poisson": float(row.get("p_team_a_win_poisson", 0.0)),
        "p_draw_poisson": float(row.get("p_draw_poisson", 0.0)),
        "p_team_b_win_poisson": float(row.get("p_team_b_win_poisson", 0.0)),
        "over_2_5_probability": float(row.get("over_2_5_probability", 0.0)),
    }


def _score_share(scores: pd.Series, score: str) -> float:
    if scores.empty:
        return 0.0
    return float((scores == score).mean())


def _series_distribution(series: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "min": float(values.min()),
        "p25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "p75": float(values.quantile(0.75)),
        "max": float(values.max()),
        "std": float(values.std()),
    }


def _top_scorelines(value: object) -> list[dict[str, object]]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            return parsed if isinstance(parsed, list) else []
        except (SyntaxError, ValueError):
            return []
    return []


def _score_total(score: str) -> int:
    try:
        left, right = score.split("-")
        return int(left) + int(right)
    except ValueError:
        return 0
