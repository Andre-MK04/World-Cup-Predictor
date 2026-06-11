from __future__ import annotations

from collections import Counter, defaultdict
import json

import numpy as np
import pandas as pd

from src import config
from src.data_loading import ensure_project_directories
from src.predict import generate_predictions
from src.simulation.simulate_scoreline import sample_scoreline_from_matrix
from src.simulation.summarize_simulations import build_country_paths, summarize


SUMMARY_PATH = config.OUTPUTS_DIR / "tournament_simulation_summary.csv"
WINNER_PATH = config.OUTPUTS_DIR / "world_cup_winner_probabilities.csv"
COUNTRY_PATHS_PATH = config.OUTPUTS_DIR / "country_paths.json"


def run_tournament_simulation(
    n_simulations: int = config.DEFAULT_SIMULATIONS,
    seed: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, object]]:
    ensure_project_directories()
    predictions = generate_predictions()
    rng = np.random.default_rng(seed)

    countries = sorted(set(predictions["team_a"]).union(predictions["team_b"]))
    groups = _country_groups(predictions)
    group_matches = _group_match_records(predictions)
    matchup_lookup = _matchup_lookup(predictions)
    scoreline_lookup = _scoreline_lookup(predictions)
    points = defaultdict(list)
    reached_counts = {country: Counter() for country in countries}
    exit_counts = {country: Counter() for country in countries}
    group_opponents = defaultdict(list)
    knockout_opponents = {country: defaultdict(Counter) for country in countries}

    for _ in range(n_simulations):
        group_rows, opponents = _simulate_group_stage_fast(countries, groups, group_matches, rng)
        for country, opps in opponents.items():
            group_opponents[country].extend(opps)
        qualified = _select_round_of_32_fast(group_rows)
        qualified_set = set(qualified)
        for row in group_rows:
            country = row["country"]
            points[country].append(float(row["points"]))
            if country in qualified_set:
                reached_counts[country]["Round of 32"] += 1
            else:
                exit_counts[country]["Group Stage"] += 1

        winner, reached, opponents_by_stage = _simulate_knockout_fast(qualified, matchup_lookup, scoreline_lookup, rng)
        for country, stage in reached.items():
            _increment_reached_stages(reached_counts[country], stage)
        for country in qualified:
            final_stage = reached.get(country, "Round of 32")
            if final_stage != "Winner":
                exit_counts[country][final_stage] += 1
        exit_counts[winner]["Winner"] += 1
        for country, stage_opponents in opponents_by_stage.items():
            for stage, opponent in stage_opponents.items():
                knockout_opponents[country][stage][opponent] += 1

    summary = summarize(countries, groups, points, reached_counts, exit_counts, n_simulations)
    paths = build_country_paths(countries, summary, group_opponents, knockout_opponents, n_simulations)
    winners = _winner_table(summary)

    summary.to_csv(SUMMARY_PATH, index=False)
    winners.to_csv(WINNER_PATH, index=False)
    with COUNTRY_PATHS_PATH.open("w", encoding="utf-8") as file:
        json.dump(paths, file, indent=2)
    _export_frontend(summary, winners, paths)
    return summary, paths


def _winner_table(summary: pd.DataFrame) -> pd.DataFrame:
    table = summary.copy().sort_values("prob_win_world_cup", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", table.index + 1)
    table = table.rename(columns={"most_common_exit_stage": "most_likely_exit_stage"})
    table["model_confidence_note"] = table["prob_win_world_cup"].map(
        lambda value: "Tournament probabilities are simulated, not deterministic."
    )
    return table[
        [
            "rank",
            "country",
            "prob_win_world_cup",
            "prob_reach_final",
            "prob_reach_semifinal",
            "prob_reach_quarterfinal",
            "prob_reach_round_of_16",
            "prob_reach_round_of_32",
            "avg_group_points",
            "most_likely_exit_stage",
            "model_confidence_note",
        ]
    ]


def _country_groups(predictions: pd.DataFrame) -> dict[str, str]:
    groups = {}
    for _, row in predictions.iterrows():
        groups[str(row["team_a"])] = str(row.get("group", ""))
        groups[str(row["team_b"])] = str(row.get("group", ""))
    return groups


def _group_match_records(predictions: pd.DataFrame) -> list[dict[str, object]]:
    return [
        {
            "team_a": str(row.team_a),
            "team_b": str(row.team_b),
            "probs": np.array([row.p_team_a_win, row.p_draw, row.p_team_b_win], dtype=float),
            "expected_goals_team_a": getattr(row, "expected_goals_team_a", np.nan),
            "expected_goals_team_b": getattr(row, "expected_goals_team_b", np.nan),
        }
        for row in predictions.itertuples(index=False)
    ]


def _matchup_lookup(predictions: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    lookup = {}
    for row in predictions.itertuples(index=False):
        team_a = str(row.team_a)
        team_b = str(row.team_b)
        probs = np.array([row.p_team_a_win, row.p_draw, row.p_team_b_win], dtype=float)
        lookup[(team_a, team_b)] = probs / probs.sum()
        lookup[(team_b, team_a)] = np.array([probs[2], probs[1], probs[0]], dtype=float) / probs.sum()
    return lookup


def _scoreline_lookup(predictions: pd.DataFrame) -> dict[tuple[str, str], tuple[float, float]]:
    lookup = {}
    if "expected_goals_team_a" not in predictions.columns or "expected_goals_team_b" not in predictions.columns:
        return lookup
    for row in predictions.itertuples(index=False):
        team_a = str(row.team_a)
        team_b = str(row.team_b)
        expected_a = float(row.expected_goals_team_a)
        expected_b = float(row.expected_goals_team_b)
        lookup[(team_a, team_b)] = (expected_a, expected_b)
        lookup[(team_b, team_a)] = (expected_b, expected_a)
    return lookup


def _simulate_group_stage_fast(
    countries: list[str],
    groups: dict[str, str],
    group_matches: list[dict[str, object]],
    rng: np.random.Generator,
) -> tuple[list[dict[str, object]], dict[str, list[str]]]:
    rows = {
        country: {"country": country, "group": groups.get(country, ""), "points": 0, "gf": 0, "ga": 0}
        for country in countries
    }
    opponents = {country: [] for country in countries}
    for match in group_matches:
        team_a = str(match["team_a"])
        team_b = str(match["team_b"])
        probs = np.asarray(match["probs"], dtype=float)
        probs = probs / probs.sum()
        if np.isfinite(float(match.get("expected_goals_team_a", np.nan))) and np.isfinite(
            float(match.get("expected_goals_team_b", np.nan))
        ):
            goals_a, goals_b = sample_scoreline_from_matrix(
                float(match["expected_goals_team_a"]),
                float(match["expected_goals_team_b"]),
                rng,
            )
            if goals_a > goals_b:
                rows[team_a]["points"] += 3
            elif goals_a < goals_b:
                rows[team_b]["points"] += 3
            else:
                rows[team_a]["points"] += 1
                rows[team_b]["points"] += 1
        else:
            outcome = int(rng.choice([0, 1, 2], p=probs))
            if outcome == 1:
                goals = int(rng.choice([0, 1, 2], p=[0.25, 0.55, 0.20]))
                goals_a, goals_b = goals, goals
                rows[team_a]["points"] += 1
                rows[team_b]["points"] += 1
            else:
                favorite_goals = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.45, 0.22, 0.08]))
                underdog_goals = int(rng.integers(0, favorite_goals))
                if outcome == 0:
                    goals_a, goals_b = favorite_goals, underdog_goals
                    rows[team_a]["points"] += 3
                else:
                    goals_a, goals_b = underdog_goals, favorite_goals
                    rows[team_b]["points"] += 3
        rows[team_a]["gf"] += goals_a
        rows[team_a]["ga"] += goals_b
        rows[team_b]["gf"] += goals_b
        rows[team_b]["ga"] += goals_a
        opponents[team_a].append(team_b)
        opponents[team_b].append(team_a)

    by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows.values():
        row["gd"] = int(row["gf"]) - int(row["ga"])
        row["_tie"] = float(rng.random())
        by_group[str(row["group"])].append(row)
    ranked_rows = []
    for group_rows in by_group.values():
        ranked = sorted(
            group_rows,
            key=lambda row: (row["points"], row["gd"], row["gf"], row["_tie"]),
            reverse=True,
        )
        for rank, row in enumerate(ranked, start=1):
            row["group_rank"] = rank
            ranked_rows.append(row)
    return ranked_rows, opponents


def _select_round_of_32_fast(group_rows: list[dict[str, object]]) -> list[str]:
    automatic = [row for row in group_rows if int(row["group_rank"]) <= 2]
    thirds = sorted(
        [row for row in group_rows if int(row["group_rank"]) == 3],
        key=lambda row: (row["points"], row["gd"], row["gf"], row["_tie"]),
        reverse=True,
    )[:8]
    qualified = automatic + thirds
    qualified = sorted(
        qualified,
        key=lambda row: (row["group_rank"], -row["points"], -row["gd"], -row["gf"], row["_tie"]),
    )
    return [str(row["country"]) for row in qualified]


def _simulate_knockout_fast(
    qualified: list[str],
    matchup_lookup: dict[tuple[str, str], np.ndarray],
    scoreline_lookup: dict[tuple[str, str], tuple[float, float]],
    rng: np.random.Generator,
) -> tuple[str, dict[str, str], dict[str, dict[str, str]]]:
    stages = ["Round of 32", "Round of 16", "Quarterfinal", "Semifinal", "Final"]
    teams = qualified[:]
    rng.shuffle(teams)
    reached = {team: "Round of 32" for team in teams}
    opponents = {team: {} for team in teams}
    for stage in stages:
        winners = []
        for index in range(0, len(teams), 2):
            team_a = teams[index]
            team_b = teams[index + 1]
            probs = matchup_lookup.get((team_a, team_b), np.array([0.365, 0.27, 0.365]))
            if (team_a, team_b) in scoreline_lookup:
                expected_a, expected_b = scoreline_lookup[(team_a, team_b)]
                goals_a, goals_b = sample_scoreline_from_matrix(expected_a, expected_b, rng)
                if goals_a > goals_b:
                    winner = team_a
                elif goals_a < goals_b:
                    winner = team_b
                else:
                    non_draw = np.array([probs[0], probs[2]], dtype=float)
                    winner = str(rng.choice([team_a, team_b], p=non_draw / non_draw.sum()))
            else:
                outcome = int(rng.choice([0, 1, 2], p=probs / probs.sum()))
                if outcome == 0:
                    winner = team_a
                elif outcome == 2:
                    winner = team_b
                else:
                    non_draw = np.array([probs[0], probs[2]], dtype=float)
                    winner = str(rng.choice([team_a, team_b], p=non_draw / non_draw.sum()))
            winners.append(winner)
            reached[winner] = _next_stage(stage)
            opponents.setdefault(team_a, {})[stage] = team_b
            opponents.setdefault(team_b, {})[stage] = team_a
        teams = winners
        if len(teams) == 1:
            return teams[0], reached, opponents
    return teams[0], reached, opponents


def _next_stage(stage: str) -> str:
    if stage == "Round of 32":
        return "Round of 16"
    if stage == "Round of 16":
        return "Quarterfinal"
    if stage == "Quarterfinal":
        return "Semifinal"
    if stage == "Semifinal":
        return "Final"
    return "Winner"


def _increment_reached_stages(counter: Counter, deepest_stage: str) -> None:
    order = ["Round of 16", "Quarterfinal", "Semifinal", "Final", "Winner"]
    if deepest_stage not in order:
        return
    for stage in order[: order.index(deepest_stage) + 1]:
        counter[stage] += 1


def _export_frontend(summary: pd.DataFrame, winners: pd.DataFrame, paths: dict[str, object]) -> None:
    config.FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_json(config.FRONTEND_DATA_DIR / "tournament_simulation_summary.json", orient="records", indent=2)
    winners.to_json(config.FRONTEND_DATA_DIR / "world_cup_winner_probabilities.json", orient="records", indent=2)
    (config.FRONTEND_DATA_DIR / "country_paths.json").write_text(json.dumps(paths, indent=2), encoding="utf-8")


if __name__ == "__main__":
    summary, _ = run_tournament_simulation()
    print(summary.head(20).to_string(index=False))
