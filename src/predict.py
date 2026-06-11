from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.data_loading import (
    ensure_project_directories,
    load_elo_ratings,
    load_fifa_rankings,
    load_historical_results,
    load_macro_country_data,
    load_match_odds,
    load_teams,
    load_world_cup_fixtures,
)
from src.explanations import explain_match_prediction
from src.features import create_prediction_features
from src.goals.goal_evaluation import compare_result_models
from src.goals.goal_features import build_goal_training_dataset
from src.goals.scoreline_diagnostics import analyze_scoreline_distribution, scoreline_warnings_for_match
from src.model import predict_probabilities, run_training_pipeline
from src.models.ensemble_model import combine_logistic_poisson_probabilities
from src.models.poisson_goal_model import (
    predict_goal_outputs,
    save_poisson_goal_model,
    train_poisson_goal_model,
)
from src.probability import probability_sanity_checks
from src.preprocessing import (
    preprocess_elo_ratings,
    preprocess_country_macro,
    preprocess_fixtures,
    preprocess_fifa_rankings,
    preprocess_historical_results,
    preprocess_odds,
    preprocess_teams,
)


def generate_predictions() -> pd.DataFrame:
    ensure_project_directories()
    trained_model = run_training_pipeline()

    historical = preprocess_historical_results(load_historical_results())
    elo = preprocess_elo_ratings(load_elo_ratings())
    fifa = preprocess_fifa_rankings(load_fifa_rankings())
    teams = preprocess_teams(load_teams())
    macro = {
        key: preprocess_country_macro(value)
        for key, value in load_macro_country_data().items()
    }
    odds = preprocess_odds(load_match_odds())
    goal_training = build_goal_training_dataset(
        historical,
        elo,
        fifa_rankings=fifa,
        teams=teams,
        macro=macro,
        odds=odds,
    )
    goal_model = train_poisson_goal_model(goal_training)
    save_poisson_goal_model(goal_model)
    _add_goal_model_comparison(goal_model.metrics, trained_model, goal_model, goal_training)
    _write_goal_model_metrics(goal_model.metrics)

    fixtures = preprocess_fixtures(load_world_cup_fixtures())
    prediction_features = create_prediction_features(
        fixtures,
        historical,
        elo,
        fifa_rankings=fifa,
        teams=teams,
        macro=macro,
        odds=odds,
    )
    logistic_probabilities = predict_probabilities(trained_model, prediction_features)
    goal_outputs = predict_goal_outputs(goal_model, prediction_features)
    poisson_probabilities = goal_outputs[
        ["p_team_a_win_poisson", "p_draw_poisson", "p_team_b_win_poisson"]
    ].to_numpy(dtype=float)
    candidate_ensemble_probabilities = combine_logistic_poisson_probabilities(
        logistic_probabilities,
        poisson_probabilities,
    )
    use_goal_ensemble = _should_use_goal_ensemble(goal_model.metrics)
    final_probabilities = candidate_ensemble_probabilities if use_goal_ensemble else logistic_probabilities

    metadata_columns = [
        column
        for column in [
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
        if column in prediction_features.columns
    ]
    output = prediction_features[metadata_columns].copy()
    output["match_id"] = output["match_id"].astype(int)
    output["date"] = pd.to_datetime(output["date"]).dt.date.astype(str)
    goal_outputs = goal_outputs.reset_index(drop=True)
    output = pd.concat([output.reset_index(drop=True), goal_outputs], axis=1)
    output["p_team_a_win_logistic"] = logistic_probabilities[:, config.RESULT_LABELS.index("team_a_win")]
    output["p_draw_logistic"] = logistic_probabilities[:, config.RESULT_LABELS.index("draw")]
    output["p_team_b_win_logistic"] = logistic_probabilities[:, config.RESULT_LABELS.index("team_b_win")]
    output["p_team_a_win_final"] = final_probabilities[:, config.RESULT_LABELS.index("team_a_win")]
    output["p_draw_final"] = final_probabilities[:, config.RESULT_LABELS.index("draw")]
    output["p_team_b_win_final"] = final_probabilities[:, config.RESULT_LABELS.index("team_b_win")]
    output["p_team_a_win"] = output["p_team_a_win_final"]
    output["p_draw"] = output["p_draw_final"]
    output["p_team_b_win"] = output["p_team_b_win_final"]
    output["final_model_used"] = "ensemble_logistic_poisson" if use_goal_ensemble else "logistic_validation_selected"

    probability_columns = ["p_team_a_win", "p_draw", "p_team_b_win"]
    label_columns = ["team_a_win", "draw", "team_b_win"]
    best_indices = np.argmax(output[probability_columns].to_numpy(), axis=1)
    output["predicted_result"] = [label_columns[index] for index in best_indices]
    output["confidence"] = output[probability_columns].max(axis=1)
    output["predicted_winner_country"] = output.apply(_predicted_winner_country, axis=1)
    output["predicted_winner_probability"] = output["confidence"]
    output["confidence_label"] = output["confidence"].map(confidence_label)
    output["scoreline_model_warnings"] = output.apply(scoreline_warnings_for_match, axis=1)

    feature_lookup = prediction_features.set_index(prediction_features["match_id"].astype(int))
    goal_lookup = output.set_index(output["match_id"].astype(int))
    output["model_explanation"] = output.apply(
        lambda row: explain_match_prediction(
            row,
            feature_lookup.loc[int(row["match_id"])],
            goal_lookup.loc[int(row["match_id"])],
        ),
        axis=1,
    )
    output["display_prediction"] = output.apply(_display_prediction, axis=1)

    numeric_probability_columns = [
        "p_team_a_win",
        "p_draw",
        "p_team_b_win",
        "p_team_a_win_logistic",
        "p_draw_logistic",
        "p_team_b_win_logistic",
        "p_team_a_win_poisson",
        "p_draw_poisson",
        "p_team_b_win_poisson",
        "p_team_a_win_final",
        "p_draw_final",
        "p_team_b_win_final",
        "confidence",
        "predicted_winner_probability",
        "expected_goals_team_a",
        "expected_goals_team_b",
        "expected_goals_team_a_raw",
        "expected_goals_team_b_raw",
        "expected_goals_team_a_adjusted",
        "expected_goals_team_b_adjusted",
        "expected_total_goals",
        "recent_attack_team_a",
        "recent_attack_team_b",
        "recent_defensive_weakness_team_a",
        "recent_defensive_weakness_team_b",
        "team_a_attack_vs_team_b_defense",
        "team_b_attack_vs_team_a_defense",
        "most_likely_scoreline_probability",
        "over_2_5_probability",
        "under_2_5_probability",
        "both_teams_to_score_probability",
        "p_over_2_5_goals",
        "p_under_2_5_goals",
        "p_both_teams_to_score",
    ]
    for column in numeric_probability_columns:
        output[column] = output[column].round(4)

    output = output.sort_values(["date", "match_id"])
    output.to_csv(config.PREDICTIONS_PATH, index=False)
    output.to_json(config.PREDICTIONS_JSON_PATH, orient="records", indent=2)
    output.to_csv(config.SCORELINE_PREDICTIONS_PATH, index=False)
    diagnostics = analyze_scoreline_distribution(output)
    _write_goal_model_diagnostics(diagnostics)

    warnings = probability_sanity_checks(output, prediction_features)
    with config.SANITY_WARNINGS_PATH.open("w", encoding="utf-8") as file:
        import json

        json.dump(warnings, file, indent=2)

    prediction_features.to_csv(config.PROCESSED_DATA_DIR / "prediction_features.csv", index=False)
    _export_frontend_data(output, warnings)
    return output


def _write_goal_model_metrics(metrics: dict[str, object]) -> None:
    import json

    with config.GOAL_MODEL_METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def _write_goal_model_diagnostics(diagnostics: dict[str, object]) -> None:
    import json

    with config.GOAL_MODEL_DIAGNOSTICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(diagnostics, file, indent=2)


def _add_goal_model_comparison(
    metrics: dict[str, object],
    logistic_model,
    goal_model,
    goal_training: pd.DataFrame,
) -> None:
    sorted_frame = goal_training.dropna(subset=["result"]).sort_values("date").reset_index(drop=True)
    if len(sorted_frame) < 10:
        return
    split_index = max(1, int(len(sorted_frame) * (1 - config.TEST_SIZE)))
    split_index = min(split_index, len(sorted_frame) - 1)
    test_frame = sorted_frame.iloc[split_index:].copy()
    logistic_probabilities = predict_probabilities(logistic_model, test_frame)
    goal_outputs = predict_goal_outputs(goal_model, test_frame)
    poisson_probabilities = goal_outputs[
        ["p_team_a_win_poisson", "p_draw_poisson", "p_team_b_win_poisson"]
    ].to_numpy(dtype=float)
    ensemble_probabilities = combine_logistic_poisson_probabilities(
        logistic_probabilities,
        poisson_probabilities,
    )
    metrics["result_model_comparison"] = compare_result_models(
        test_frame["result"],
        logistic_probabilities,
        poisson_probabilities,
        ensemble_probabilities,
    )
    metrics["ensemble_selection"] = {
        "selected_for_final_predictions": _should_use_goal_ensemble(metrics),
        "rule": "Use logistic+Poisson ensemble only when validation log loss improves over logistic.",
        "weights": config.MODEL_WEIGHTS,
    }


def _should_use_goal_ensemble(metrics: dict[str, object]) -> bool:
    comparison = metrics.get("result_model_comparison", [])
    if not isinstance(comparison, list):
        return False
    rows = {str(row.get("model_name")): row for row in comparison if isinstance(row, dict)}
    logistic = rows.get("logistic")
    ensemble = rows.get("ensemble")
    if not logistic or not ensemble:
        return False
    return float(ensemble.get("result_log_loss", float("inf"))) < float(
        logistic.get("result_log_loss", float("inf"))
    )


def confidence_label(confidence: float) -> str:
    if confidence < 0.45:
        return "Very uncertain"
    if confidence < 0.60:
        return "Moderate"
    if confidence < 0.75:
        return "Strong"
    return "Very strong"


def _predicted_winner_country(row: pd.Series) -> str:
    if row["predicted_result"] == "team_a_win":
        return str(row["team_a"])
    if row["predicted_result"] == "team_b_win":
        return str(row["team_b"])
    return "Draw"


def _display_prediction(row: pd.Series) -> dict[str, float]:
    return {
        str(row["team_a"]): float(row["p_team_a_win"]),
        "Draw": float(row["p_draw"]),
        str(row["team_b"]): float(row["p_team_b_win"]),
    }


def _export_frontend_data(predictions: pd.DataFrame, warnings: list[dict[str, object]]) -> None:
    config.FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_json(config.FRONTEND_DATA_DIR / "predictions.json", orient="records", indent=2)
    if config.MODEL_METRICS_PATH.exists():
        (config.FRONTEND_DATA_DIR / "model_metrics.json").write_text(
            config.MODEL_METRICS_PATH.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    if config.GOAL_MODEL_METRICS_PATH.exists():
        (config.FRONTEND_DATA_DIR / "goal_model_metrics.json").write_text(
            config.GOAL_MODEL_METRICS_PATH.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    if config.GOAL_MODEL_DIAGNOSTICS_PATH.exists():
        (config.FRONTEND_DATA_DIR / "goal_model_diagnostics.json").write_text(
            config.GOAL_MODEL_DIAGNOSTICS_PATH.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    if config.TEAMS_2026_PATH.exists():
        pd.read_csv(config.TEAMS_2026_PATH).to_json(
            config.FRONTEND_DATA_DIR / "teams.json",
            orient="records",
            indent=2,
        )
    if config.KNOCKOUT_SCHEDULE_2026_PATH.exists():
        pd.read_csv(config.KNOCKOUT_SCHEDULE_2026_PATH).to_json(
            config.FRONTEND_DATA_DIR / "knockout.json",
            orient="records",
            indent=2,
        )
    import json

    (config.FRONTEND_DATA_DIR / "prediction_warnings.json").write_text(
        json.dumps(warnings, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    predictions = generate_predictions()
    print(predictions.to_string(index=False))
