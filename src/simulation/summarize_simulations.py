from __future__ import annotations

from collections import Counter, defaultdict

import pandas as pd


STAGE_COLUMNS = {
    "Round of 32": "prob_reach_round_of_32",
    "Round of 16": "prob_reach_round_of_16",
    "Quarterfinal": "prob_reach_quarterfinal",
    "Semifinal": "prob_reach_semifinal",
    "Final": "prob_reach_final",
    "Winner": "prob_win_world_cup",
}


def summarize(
    countries: list[str],
    groups: dict[str, str],
    points: dict[str, list[float]],
    reached_counts: dict[str, Counter],
    exit_counts: dict[str, Counter],
    simulations: int,
) -> pd.DataFrame:
    rows = []
    for country in countries:
        row = {
            "country": country,
            "group": groups.get(country, ""),
            "avg_group_points": sum(points[country]) / max(len(points[country]), 1),
            "most_common_exit_stage": _most_common(exit_counts[country]),
            "average_finish_position": 0.0,
        }
        for stage, column in STAGE_COLUMNS.items():
            row[column] = reached_counts[country][stage] / simulations
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("prob_win_world_cup", ascending=False)
    summary["average_finish_position"] = range(1, len(summary) + 1)
    return summary


def build_country_paths(
    countries: list[str],
    summary: pd.DataFrame,
    group_opponents: dict[str, list[str]],
    knockout_opponents: dict[str, dict[str, Counter]],
    simulations: int,
) -> dict[str, object]:
    lookup = summary.set_index("country").to_dict(orient="index")
    paths = {}
    for country in countries:
        country_summary = lookup.get(country, {})
        path = [
            {
                "stage": "Group Stage",
                "opponents": sorted(set(group_opponents.get(country, []))),
                "expected_points": country_summary.get("avg_group_points", 0.0),
                "prob_advance": country_summary.get("prob_reach_round_of_32", 0.0),
            }
        ]
        for stage in ["Round of 32", "Round of 16", "Quarterfinal", "Semifinal", "Final"]:
            counter = knockout_opponents[country].get(stage, Counter())
            opponent, count = ("TBD", 0) if not counter else counter.most_common(1)[0]
            reach_key = {
                "Round of 32": "prob_reach_round_of_32",
                "Round of 16": "prob_reach_round_of_16",
                "Quarterfinal": "prob_reach_quarterfinal",
                "Semifinal": "prob_reach_semifinal",
                "Final": "prob_reach_final",
            }[stage]
            next_key = {
                "Round of 32": "prob_reach_round_of_16",
                "Round of 16": "prob_reach_quarterfinal",
                "Quarterfinal": "prob_reach_semifinal",
                "Semifinal": "prob_reach_final",
                "Final": "prob_win_world_cup",
            }[stage]
            reach = country_summary.get(reach_key, 0.0)
            win_stage = country_summary.get(next_key, 0.0) / reach if reach else 0.0
            path.append(
                {
                    "stage": stage,
                    "most_likely_opponent": opponent,
                    "probability_of_facing_opponent": count / simulations,
                    "prob_reach_stage": reach,
                    "prob_win_stage": win_stage,
                }
            )
        paths[country] = {
            "prob_win_world_cup": country_summary.get("prob_win_world_cup", 0.0),
            "prob_reach_final": country_summary.get("prob_reach_final", 0.0),
            "prob_reach_semifinal": country_summary.get("prob_reach_semifinal", 0.0),
            "prob_reach_quarterfinal": country_summary.get("prob_reach_quarterfinal", 0.0),
            "most_likely_path": path,
        }
    return paths


def _most_common(counter: Counter) -> str:
    if not counter:
        return "Group Stage"
    return counter.most_common(1)[0][0]
