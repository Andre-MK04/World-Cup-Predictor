from __future__ import annotations

import pandas as pd


def prepare_odds_features(odds: pd.DataFrame) -> pd.DataFrame:
    if odds.empty:
        return odds
    df = odds.copy()
    for column in ["odds_team_a_win", "odds_draw", "odds_team_b_win"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["raw_prob_team_a"] = 1 / df["odds_team_a_win"]
    df["raw_prob_draw"] = 1 / df["odds_draw"]
    df["raw_prob_team_b"] = 1 / df["odds_team_b_win"]
    total = df[["raw_prob_team_a", "raw_prob_draw", "raw_prob_team_b"]].sum(axis=1)
    df["odds_implied_prob_team_a"] = df["raw_prob_team_a"] / total
    df["odds_implied_prob_draw"] = df["raw_prob_draw"] / total
    df["odds_implied_prob_team_b"] = df["raw_prob_team_b"] / total
    df["odds_favorite_probability"] = df[
        ["odds_implied_prob_team_a", "odds_implied_prob_draw", "odds_implied_prob_team_b"]
    ].max(axis=1)
    return df


def odds_features_for_match(match_id: object, odds: pd.DataFrame) -> dict[str, float]:
    defaults = {
        "odds_implied_prob_team_a": 0.0,
        "odds_implied_prob_draw": 0.0,
        "odds_implied_prob_team_b": 0.0,
        "odds_favorite_probability": 0.0,
    }
    if odds.empty or "match_id" not in odds.columns:
        return defaults
    rows = odds[odds["match_id"] == match_id]
    if rows.empty:
        return defaults
    row = rows.iloc[-1]
    return {key: float(row.get(key, 0.0) if pd.notna(row.get(key, 0.0)) else 0.0) for key in defaults}
