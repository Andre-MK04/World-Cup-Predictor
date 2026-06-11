from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation.simulate_match import simulate_group_match


def simulate_group_stage(predictions: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    rows: dict[str, dict[str, object]] = {}
    opponents: dict[str, list[str]] = {}
    for team in sorted(set(predictions["team_a"]).union(predictions["team_b"])):
        group = _team_group(team, predictions)
        rows[team] = {"country": team, "group": group, "points": 0, "gf": 0, "ga": 0}
        opponents[team] = []

    for _, match in predictions.iterrows():
        outcome, goals_a, goals_b = simulate_group_match(match, rng)
        team_a = str(match["team_a"])
        team_b = str(match["team_b"])
        opponents[team_a].append(team_b)
        opponents[team_b].append(team_a)
        rows[team_a]["gf"] += goals_a
        rows[team_a]["ga"] += goals_b
        rows[team_b]["gf"] += goals_b
        rows[team_b]["ga"] += goals_a
        if outcome == "team_a_win":
            rows[team_a]["points"] += 3
        elif outcome == "team_b_win":
            rows[team_b]["points"] += 3
        else:
            rows[team_a]["points"] += 1
            rows[team_b]["points"] += 1

    table = pd.DataFrame(rows.values())
    table["gd"] = table["gf"] - table["ga"]
    ranked = (
        table.sample(frac=1, random_state=int(rng.integers(0, 1_000_000)))
        .sort_values(["group", "points", "gd", "gf"], ascending=[True, False, False, False])
        .copy()
    )
    ranked["group_rank"] = ranked.groupby("group").cumcount() + 1
    return ranked, opponents


def select_round_of_32(group_table: pd.DataFrame) -> list[str]:
    automatic = group_table[group_table["group_rank"] <= 2].copy()
    thirds = (
        group_table[group_table["group_rank"] == 3]
        .sort_values(["points", "gd", "gf"], ascending=False)
        .head(8)
    )
    qualified = pd.concat([automatic, thirds], ignore_index=True)
    return qualified.sort_values(["group_rank", "points", "gd", "gf"], ascending=[True, False, False, False])[
        "country"
    ].tolist()


def _team_group(team: str, predictions: pd.DataFrame) -> str:
    rows = predictions[(predictions["team_a"] == team) | (predictions["team_b"] == team)]
    if rows.empty or "group" not in rows.columns:
        return ""
    return str(rows.iloc[0]["group"])
