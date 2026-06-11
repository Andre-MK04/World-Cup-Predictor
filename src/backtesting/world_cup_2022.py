from __future__ import annotations

from collections import defaultdict
import json

import numpy as np
import pandas as pd

from src import config
from src.data_loading import (
    ensure_project_directories,
    load_elo_ratings,
    load_fifa_rankings,
    load_historical_results,
    load_macro_country_data,
    load_teams,
)
from src.evaluation import evaluate_probabilities
from src.explanations import explain_match_prediction
from src.features import create_prediction_features, create_training_features
from src.model import TrainedModel, predict_probabilities, train_logistic_regression
from src.models.elo_baseline import predict_elo_baseline
from src.preprocessing import (
    parse_bool,
    preprocess_country_macro,
    preprocess_elo_ratings,
    preprocess_fifa_rankings,
    preprocess_historical_results,
    preprocess_teams,
    standardize_team_name,
)
from src.probability import apply_probability_safety_guard, confidence_label


DEFAULT_SIMULATIONS = 10000


def run_world_cup_2022_backtest(
    n_simulations: int = DEFAULT_SIMULATIONS,
    seed: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Predict Qatar 2022 group-stage matches from pre-tournament knowledge only.

    Actual 2022 results are used only after predictions are generated, for scoring.
    With the included tiny sample dataset, the logistic model may not have enough
    pre-2022 rows to train honestly; in that case this falls back to the current
    Elo + recent-form + head-to-head probability logic instead of leaking future
    World Cup results.
    """
    ensure_project_directories()
    actual_matches = _load_2022_group_stage()
    first_fixture_date = actual_matches["date"].min()
    cutoff_date = first_fixture_date

    historical = preprocess_historical_results(load_historical_results())
    pre_tournament_history = historical[historical["date"] < cutoff_date].copy()
    elo = preprocess_elo_ratings(load_elo_ratings())
    fifa = preprocess_fifa_rankings(load_fifa_rankings())
    teams = preprocess_teams(load_teams())
    macro = {
        key: preprocess_country_macro(value)
        for key, value in load_macro_country_data().items()
    }

    fixtures = actual_matches.drop(columns=["team_a_score", "team_b_score", "result"]).copy()
    prediction_features = create_prediction_features(
        fixtures,
        pre_tournament_history,
        elo,
        fifa_rankings=fifa,
        teams=teams,
        macro=macro,
    )

    trained_model, model_note = _train_pre_tournament_model(pre_tournament_history, elo, fifa, teams, macro)
    if trained_model is None:
        raw_probabilities = predict_elo_baseline(prediction_features)
        probabilities = apply_probability_safety_guard(raw_probabilities, prediction_features)
        model_name = "elo_form_h2h_fallback"
    else:
        probabilities = predict_probabilities(trained_model, prediction_features)
        model_name = "pre_tournament_calibrated_logistic"

    predictions = _build_prediction_output(actual_matches, prediction_features, probabilities)
    metrics = _build_metrics(
        predictions,
        prediction_features,
        model_name,
        model_note,
        cutoff_date,
        len(pre_tournament_history),
    )
    group_simulation = _simulate_2022_group_stage(predictions, n_simulations, seed)
    metrics["group_stage_simulation"] = _simulation_metrics(group_simulation, n_simulations)

    predictions.to_csv(config.BACKTEST_2022_PREDICTIONS_PATH, index=False)
    group_simulation.to_csv(config.BACKTEST_2022_GROUP_SIMULATION_PATH, index=False)
    with config.BACKTEST_2022_METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    _export_frontend(predictions, group_simulation, metrics)
    return predictions, metrics


def _load_2022_group_stage() -> pd.DataFrame:
    raw = pd.read_csv(config.WORLD_CUP_2022_GROUP_STAGE_PATH)
    required = {"match_id", "date", "team_a", "team_b", "team_a_score", "team_b_score", "group"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required 2022 backtest columns: {missing}")

    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["team_a"] = df["team_a"].map(standardize_team_name)
    df["team_b"] = df["team_b"].map(standardize_team_name)
    df["team_a_score"] = pd.to_numeric(df["team_a_score"], errors="coerce")
    df["team_b_score"] = pd.to_numeric(df["team_b_score"], errors="coerce")
    df["neutral"] = df.get("neutral", True).map(parse_bool)
    df["result"] = np.select(
        [
            df["team_a_score"] > df["team_b_score"],
            df["team_a_score"] == df["team_b_score"],
            df["team_a_score"] < df["team_b_score"],
        ],
        config.RESULT_LABELS,
        default="unknown",
    )
    df = df.dropna(subset=["date", "team_a", "team_b", "team_a_score", "team_b_score"])
    df = df[df["result"] != "unknown"]
    return df.sort_values(["date", "match_id"]).reset_index(drop=True)


def _train_pre_tournament_model(
    pre_tournament_history: pd.DataFrame,
    elo: pd.DataFrame,
    fifa: pd.DataFrame,
    teams: pd.DataFrame,
    macro: dict[str, pd.DataFrame],
) -> tuple[TrainedModel | None, str]:
    if len(pre_tournament_history) < 10:
        return None, (
            "Skipped logistic training because the local sample has fewer than 10 "
            "pre-tournament historical matches. Add the full martj42 historical "
            "results CSV for a stronger 2022 backtest."
        )
    if set(config.RESULT_LABELS) - set(pre_tournament_history["result"]):
        return None, (
            "Skipped logistic training because the pre-tournament sample does not "
            "contain all three result classes."
        )

    try:
        features = create_training_features(
            pre_tournament_history,
            elo,
            fifa_rankings=fifa,
            teams=teams,
            macro=macro,
        )
        return train_logistic_regression(features), "Trained on matches strictly before 2022-11-20."
    except ValueError as error:
        return None, f"Skipped logistic training: {error}"


def _build_prediction_output(
    actual_matches: pd.DataFrame,
    prediction_features: pd.DataFrame,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    actual_by_match = actual_matches.set_index("match_id")
    output_columns = [
        "match_id",
        "date",
        "team_a",
        "team_b",
        "group",
        "round",
        "stadium",
        "city",
        "country",
        "kickoff_local",
    ]
    output = prediction_features[[column for column in output_columns if column in prediction_features.columns]].copy()
    output["match_id"] = output["match_id"].astype(int)
    output["date"] = pd.to_datetime(output["date"]).dt.date.astype(str)
    output["p_team_a_win"] = probabilities[:, 0]
    output["p_draw"] = probabilities[:, 1]
    output["p_team_b_win"] = probabilities[:, 2]

    probability_columns = ["p_team_a_win", "p_draw", "p_team_b_win"]
    best_indices = np.argmax(output[probability_columns].to_numpy(), axis=1)
    output["predicted_result"] = [config.RESULT_LABELS[index] for index in best_indices]
    output["confidence"] = output[probability_columns].max(axis=1)
    output["confidence_label"] = output["confidence"].map(confidence_label)
    output["predicted_winner_country"] = output.apply(_predicted_winner_country, axis=1)
    output["predicted_winner_probability"] = output["confidence"]

    output["actual_team_a_score"] = output["match_id"].map(actual_by_match["team_a_score"])
    output["actual_team_b_score"] = output["match_id"].map(actual_by_match["team_b_score"])
    output["actual_result"] = output["match_id"].map(actual_by_match["result"])
    output["correct"] = output["predicted_result"] == output["actual_result"]
    output["opening_fixture"] = output["match_id"] <= 16

    feature_lookup = prediction_features.set_index(prediction_features["match_id"].astype(int))
    output["model_explanation"] = output.apply(
        lambda row: explain_match_prediction(row, feature_lookup.loc[int(row["match_id"])]),
        axis=1,
    )
    output["display_prediction"] = output.apply(
        lambda row: {
            str(row["team_a"]): round(float(row["p_team_a_win"]), 4),
            "Draw": round(float(row["p_draw"]), 4),
            str(row["team_b"]): round(float(row["p_team_b_win"]), 4),
        },
        axis=1,
    )

    for column in probability_columns + ["confidence", "predicted_winner_probability"]:
        output[column] = output[column].round(4)
    return output.sort_values("match_id").reset_index(drop=True)


def _build_metrics(
    predictions: pd.DataFrame,
    prediction_features: pd.DataFrame,
    model_name: str,
    model_note: str,
    cutoff_date: pd.Timestamp,
    pre_tournament_rows: int,
) -> dict[str, object]:
    probabilities = predictions[["p_team_a_win", "p_draw", "p_team_b_win"]].to_numpy(dtype=float)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    y_true = predictions["actual_result"]
    elo_baseline = apply_probability_safety_guard(predict_elo_baseline(prediction_features), prediction_features)
    metrics = evaluate_probabilities(
        y_true,
        probabilities,
        config.RESULT_LABELS,
        model_name=model_name,
        baseline_probabilities={
            "random": np.tile(np.array([1 / 3, 1 / 3, 1 / 3]), (len(predictions), 1)),
            "elo": elo_baseline,
        },
    )
    opening = predictions[predictions["opening_fixture"]].copy()
    opening_probs = opening[["p_team_a_win", "p_draw", "p_team_b_win"]].to_numpy(dtype=float)
    opening_probs = opening_probs / opening_probs.sum(axis=1, keepdims=True)
    opening_metrics = evaluate_probabilities(
        opening["actual_result"],
        opening_probs,
        config.RESULT_LABELS,
        model_name=f"{model_name}_opening_fixtures",
    )

    metrics.update(
        {
            "backtest_name": "FIFA World Cup 2022 group-stage pre-tournament backtest",
            "cutoff_date": str(cutoff_date.date()),
            "matches_evaluated": int(len(predictions)),
            "opening_fixtures_evaluated": int(len(opening)),
            "pre_tournament_historical_rows": int(pre_tournament_rows),
            "model_note": model_note,
            "leakage_rule": (
                "Predictions use only historical matches dated before the first 2022 World Cup "
                "fixture. Actual 2022 results are joined only after prediction for evaluation."
            ),
            "opening_fixture_metrics": {
                key: opening_metrics[key]
                for key in [
                    "accuracy",
                    "balanced_accuracy",
                    "top_2_accuracy",
                    "log_loss",
                    "brier_score",
                    "calibration_error",
                    "confusion_matrix",
                    "class_distribution",
                ]
            },
            "data_limitations": [
                "The included local historical dataset is a small sample, not the full martj42 dataset.",
                "Many 2022 teams have neutral/default Elo or macro values unless richer raw CSVs are added.",
                "Use log loss, Brier score, calibration, and top-2 accuracy alongside raw accuracy.",
            ],
        }
    )
    return metrics


def _simulate_2022_group_stage(
    predictions: pd.DataFrame,
    n_simulations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = sorted(set(predictions["team_a"]).union(predictions["team_b"]))
    groups = _country_groups(predictions)
    actual_table = _actual_group_table(predictions).set_index("country")
    totals = {
        country: {
            "points": [],
            "win_group": 0,
            "qualify": 0,
        }
        for country in countries
    }

    match_records = [
        {
            "team_a": row.team_a,
            "team_b": row.team_b,
            "group": row.group,
            "probs": np.array([row.p_team_a_win, row.p_draw, row.p_team_b_win], dtype=float),
        }
        for row in predictions.itertuples(index=False)
    ]

    for _ in range(n_simulations):
        table = _simulate_group_table(countries, groups, match_records, rng)
        for row in table:
            country = str(row["country"])
            totals[country]["points"].append(float(row["points"]))
            if int(row["group_rank"]) == 1:
                totals[country]["win_group"] += 1
            if int(row["group_rank"]) <= 2:
                totals[country]["qualify"] += 1

    rows = []
    for country in countries:
        actual = actual_table.loc[country]
        prob_win_group = totals[country]["win_group"] / n_simulations
        prob_qualify = totals[country]["qualify"] / n_simulations
        projected_qualified = prob_qualify >= 0.5
        rows.append(
            {
                "country": country,
                "group": groups[country],
                "avg_group_points_simulated": round(float(np.mean(totals[country]["points"])), 4),
                "prob_win_group": round(float(prob_win_group), 4),
                "prob_qualify_round_of_16": round(float(prob_qualify), 4),
                "projected_qualified": bool(projected_qualified),
                "actual_group_points": int(actual["points"]),
                "actual_goal_difference": int(actual["gd"]),
                "actual_group_rank": int(actual["group_rank"]),
                "actual_qualified_round_of_16": bool(actual["group_rank"] <= 2),
                "qualified_projection_correct": bool(projected_qualified == (actual["group_rank"] <= 2)),
            }
        )
    return pd.DataFrame(rows).sort_values(["group", "prob_qualify_round_of_16"], ascending=[True, False])


def _simulate_group_table(
    countries: list[str],
    groups: dict[str, str],
    match_records: list[dict[str, object]],
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    rows = {
        country: {"country": country, "group": groups[country], "points": 0, "gf": 0, "ga": 0}
        for country in countries
    }
    for match in match_records:
        team_a = str(match["team_a"])
        team_b = str(match["team_b"])
        probs = np.asarray(match["probs"], dtype=float)
        outcome = int(rng.choice([0, 1, 2], p=probs / probs.sum()))
        goals_a, goals_b = _sample_score(outcome, rng)
        rows[team_a]["gf"] += goals_a
        rows[team_a]["ga"] += goals_b
        rows[team_b]["gf"] += goals_b
        rows[team_b]["ga"] += goals_a
        if outcome == 0:
            rows[team_a]["points"] += 3
        elif outcome == 2:
            rows[team_b]["points"] += 3
        else:
            rows[team_a]["points"] += 1
            rows[team_b]["points"] += 1

    grouped = defaultdict(list)
    for row in rows.values():
        row["gd"] = int(row["gf"]) - int(row["ga"])
        row["_tie"] = float(rng.random())
        grouped[str(row["group"])].append(row)

    ranked_rows = []
    for group_rows in grouped.values():
        ranked = sorted(
            group_rows,
            key=lambda row: (row["points"], row["gd"], row["gf"], row["_tie"]),
            reverse=True,
        )
        for rank, row in enumerate(ranked, start=1):
            row["group_rank"] = rank
            ranked_rows.append(row)
    return ranked_rows


def _sample_score(outcome: int, rng: np.random.Generator) -> tuple[int, int]:
    if outcome == 1:
        goals = int(rng.choice([0, 1, 2], p=[0.25, 0.55, 0.20]))
        return goals, goals
    winner_goals = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.45, 0.22, 0.08]))
    loser_goals = int(rng.integers(0, winner_goals))
    if outcome == 0:
        return winner_goals, loser_goals
    return loser_goals, winner_goals


def _actual_group_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = {
        country: {"country": country, "group": group, "points": 0, "gf": 0, "ga": 0}
        for country, group in _country_groups(predictions).items()
    }
    for row in predictions.itertuples(index=False):
        team_a = str(row.team_a)
        team_b = str(row.team_b)
        goals_a = int(row.actual_team_a_score)
        goals_b = int(row.actual_team_b_score)
        rows[team_a]["gf"] += goals_a
        rows[team_a]["ga"] += goals_b
        rows[team_b]["gf"] += goals_b
        rows[team_b]["ga"] += goals_a
        if goals_a > goals_b:
            rows[team_a]["points"] += 3
        elif goals_a < goals_b:
            rows[team_b]["points"] += 3
        else:
            rows[team_a]["points"] += 1
            rows[team_b]["points"] += 1

    table = pd.DataFrame(rows.values())
    table["gd"] = table["gf"] - table["ga"]
    return (
        table.sort_values(["group", "points", "gd", "gf"], ascending=[True, False, False, False])
        .assign(group_rank=lambda df: df.groupby("group").cumcount() + 1)
        .reset_index(drop=True)
    )


def _simulation_metrics(group_simulation: pd.DataFrame, n_simulations: int) -> dict[str, object]:
    qualification_accuracy = float(group_simulation["qualified_projection_correct"].mean())
    winner_rows = group_simulation.loc[
        group_simulation.groupby("group")["prob_win_group"].idxmax()
    ].copy()
    group_winner_accuracy = float((winner_rows["actual_group_rank"] == 1).mean())
    return {
        "simulations": int(n_simulations),
        "qualification_projection_accuracy": qualification_accuracy,
        "group_winner_projection_accuracy": group_winner_accuracy,
        "projected_group_winners": winner_rows[["group", "country", "prob_win_group"]].to_dict("records"),
    }


def _country_groups(predictions: pd.DataFrame) -> dict[str, str]:
    groups = {}
    for row in predictions.itertuples(index=False):
        groups[str(row.team_a)] = str(row.group)
        groups[str(row.team_b)] = str(row.group)
    return groups


def _predicted_winner_country(row: pd.Series) -> str:
    if row["predicted_result"] == "team_a_win":
        return str(row["team_a"])
    if row["predicted_result"] == "team_b_win":
        return str(row["team_b"])
    return "Draw"


def _export_frontend(
    predictions: pd.DataFrame,
    group_simulation: pd.DataFrame,
    metrics: dict[str, object],
) -> None:
    config.FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_json(
        config.FRONTEND_DATA_DIR / "backtest_2022_predictions.json",
        orient="records",
        indent=2,
    )
    group_simulation.to_json(
        config.FRONTEND_DATA_DIR / "backtest_2022_group_simulation.json",
        orient="records",
        indent=2,
    )
    (config.FRONTEND_DATA_DIR / "backtest_2022_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    predictions_frame, metrics_payload = run_world_cup_2022_backtest()
    print(json.dumps(metrics_payload, indent=2))
    print(predictions_frame.head(16).to_string(index=False))
