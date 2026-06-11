from __future__ import annotations

import pandas as pd


def explain_match_prediction(
    match: pd.Series,
    features: pd.Series,
    goal_prediction: pd.Series | None = None,
) -> str:
    favorite = _favorite_name(match)
    confidence = float(match["predicted_winner_probability"])
    team_a = str(match["team_a"])
    team_b = str(match["team_b"])

    parts = []
    elo_diff = float(features.get("elo_diff", 0))
    form_diff = float(features.get("recent_form_diff_last_5", 0))
    weighted_form_diff = float(features.get("weighted_form_diff_last_5", form_diff))
    goal_diff = float(features.get("goal_difference_last_10_diff", 0))
    h2h_matches = int(float(features.get("h2h_matches_last_5", 0) or 0))
    h2h_points_diff = float(features.get("h2h_points_per_match_diff_last_5", 0))
    h2h_last_points = float(features.get("h2h_last_match_team_a_points", 1))
    rest_diff = features.get("rest_days_diff")

    if goal_prediction is not None:
        expected_a = goal_prediction.get("expected_goals_team_a")
        expected_b = goal_prediction.get("expected_goals_team_b")
        most_likely_score = goal_prediction.get("most_likely_score")
        draw_probability = goal_prediction.get("p_draw_poisson", goal_prediction.get("p_draw_final"))
        if pd.notna(expected_a) and pd.notna(expected_b):
            stronger_xg = team_a if float(expected_a) >= float(expected_b) else team_b
            parts.append(
                f"The goal model projects {team_a} at {float(expected_a):.2f} expected goals "
                f"and {team_b} at {float(expected_b):.2f}, giving {stronger_xg} the xG edge."
            )
        if most_likely_score:
            parts.append(f"The most likely individual scoreline is {most_likely_score}.")
        if pd.notna(draw_probability) and float(draw_probability) >= 0.22:
            parts.append("The scoreline model keeps the draw probability meaningful.")

    if abs(elo_diff) >= 80:
        stronger = team_a if elo_diff > 0 else team_b
        parts.append(f"{stronger} has the stronger Elo profile.")
    elif abs(elo_diff) >= 25:
        stronger = team_a if elo_diff > 0 else team_b
        parts.append(f"{stronger} has a modest Elo edge.")
    else:
        parts.append("The Elo ratings suggest a relatively balanced match.")

    form_signal = weighted_form_diff if abs(weighted_form_diff) >= abs(form_diff) else form_diff
    if abs(form_signal) >= 0.6:
        stronger = team_a if form_signal > 0 else team_b
        parts.append(f"{stronger} has better recent form over the last five matches.")
    elif abs(form_signal) >= 0.25:
        stronger = team_a if form_signal > 0 else team_b
        parts.append(f"{stronger} has a small recent-form advantage.")

    if h2h_matches > 0:
        if abs(h2h_points_diff) >= 0.6:
            stronger = team_a if h2h_points_diff > 0 else team_b
            parts.append(
                f"{stronger} has had the better results in the last {h2h_matches} head-to-head meeting"
                f"{'' if h2h_matches == 1 else 's'}."
            )
        elif h2h_matches >= 2:
            parts.append(f"The last {h2h_matches} head-to-head meetings are fairly balanced.")

        if h2h_last_points == 3:
            parts.append(f"{team_a} won the most recent meeting between these countries.")
        elif h2h_last_points == 0:
            parts.append(f"{team_b} won the most recent meeting between these countries.")
        else:
            parts.append("The most recent meeting between these countries was a draw.")

    if abs(goal_diff) >= 6:
        stronger = team_a if goal_diff > 0 else team_b
        parts.append(f"{stronger} has the better recent goal-difference trend.")

    if int(features.get("is_host_team_a", 0)) == 1:
        parts.append(f"{team_a} also has host advantage.")
    if int(features.get("is_host_team_b", 0)) == 1:
        parts.append(f"{team_b} also has host advantage.")
    if int(features.get("is_neutral_venue", 0)) == 1:
        parts.append("The match is listed as a neutral venue.")

    if pd.notna(rest_diff) and abs(float(rest_diff)) >= 2:
        better_rest = team_a if float(rest_diff) > 0 else team_b
        parts.append(f"{better_rest} has more rest days.")

    balance_note = _confidence_note(confidence, favorite, team_a, team_b)
    return " ".join(parts + [balance_note])


def _confidence_note(confidence: float, favorite: str, team_a: str, team_b: str) -> str:
    if confidence < 0.45:
        return f"The model treats {team_a} vs {team_b} as highly uncertain, with no clear favorite."
    if confidence < 0.60:
        return f"{favorite} is only moderately favored, so the match remains balanced."
    if confidence < 0.75:
        return f"{favorite} is a clear favorite, but the model still leaves meaningful upset and draw chances."
    return f"{favorite} is a strong favorite, but this is still a probabilistic forecast, not a guarantee."


def _favorite_name(match: pd.Series) -> str:
    predicted = str(match["predicted_result"])
    if predicted == "team_a_win":
        return str(match["team_a"])
    if predicted == "team_b_win":
        return str(match["team_b"])
    return "Draw"
