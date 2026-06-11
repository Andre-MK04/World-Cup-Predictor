from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.data_loading import (
    ensure_project_directories,
    load_elo_ratings,
    load_fifa_rankings,
    load_historical_results,
    load_macro_country_data,
    load_match_odds,
    load_teams,
)
from src.evaluation import evaluate_probabilities
from src.features import create_training_features
from src.models.elo_baseline import predict_elo_baseline
from src.models.fifa_baseline import predict_fifa_baseline
from src.models.gradient_boosting_model import fit_predict_gradient_boosting
from src.models.macro_baseline import predict_macro_baseline
from src.models.odds_baseline import predict_odds_baseline
from src.preprocessing import (
    preprocess_country_macro,
    preprocess_elo_ratings,
    preprocess_fifa_rankings,
    preprocess_historical_results,
    preprocess_odds,
    preprocess_teams,
)


@dataclass
class TrainedModel:
    pipeline: object
    feature_columns: list[str]
    class_order: list[str]
    metrics: dict[str, object]


def train_logistic_regression(feature_frame: pd.DataFrame) -> TrainedModel:
    train_df, test_df = chronological_split(feature_frame, config.TEST_SIZE)
    feature_columns = config.FEATURE_COLUMNS

    base_train_df, calibration_df = chronological_calibration_split(train_df)
    x_train = base_train_df[feature_columns]
    y_train = base_train_df["result"]
    x_test = test_df[feature_columns]
    y_test = test_df["result"]

    base_pipeline = build_logistic_pipeline()
    base_pipeline.fit(x_train, y_train)
    estimator: object = base_pipeline
    calibration_status = "skipped"

    if _can_calibrate(calibration_df):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                calibrator = CalibratedClassifierCV(
                    estimator=base_pipeline,
                    method="sigmoid",
                    cv="prefit",
                )
                calibrator.fit(calibration_df[feature_columns], calibration_df["result"])
            estimator = calibrator
            calibration_status = "sigmoid_calibrated_on_chronological_holdout"
        except ValueError as error:
            calibration_status = f"skipped: {error}"

    probabilities = _predict_with_fixed_class_order(estimator, x_test, config.RESULT_LABELS)
    baseline_probabilities = _baseline_probabilities(train_df, test_df)
    metrics = evaluate_probabilities(
        y_test,
        probabilities,
        config.RESULT_LABELS,
        model_name="calibrated_logistic",
        baseline_probabilities=baseline_probabilities,
    )
    metrics["model_comparison"] = _model_comparison(y_test, probabilities, baseline_probabilities)
    metrics["train_rows"] = int(len(train_df))
    metrics["base_train_rows"] = int(len(base_train_df))
    metrics["calibration_rows"] = int(len(calibration_df))
    metrics["test_rows"] = int(len(test_df))
    metrics["split_date_min_test"] = str(test_df["date"].min().date())
    metrics["model_type"] = "regularized_multinomial_logistic_regression"
    metrics["training_date_utc"] = datetime.now(timezone.utc).isoformat()
    metrics["feature_columns"] = feature_columns
    metrics["calibration"] = {
        "status": calibration_status,
        "curve": metrics.get("calibration", []),
    }
    metrics["probability_guardrail"] = {
        "floor": config.PROBABILITY_FLOOR,
        "draw_floor": config.DRAW_PROBABILITY_FLOOR,
        "ceiling": config.PROBABILITY_CEILING,
        "football_prior": config.FOOTBALL_CLASS_PRIOR,
        "prior_blend_weight": config.PRIOR_BLEND_WEIGHT,
        "note": "Clipping is a final safety guard against impossible display probabilities, not a replacement for calibration.",
    }

    return TrainedModel(
        pipeline=estimator,
        feature_columns=feature_columns,
        class_order=config.RESULT_LABELS,
        metrics=metrics,
    )


def build_logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    C=0.25,
                    penalty="l2",
                    class_weight="balanced",
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


def chronological_split(
    feature_frame: pd.DataFrame,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = feature_frame.dropna(subset=["result"]).sort_values("date").reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Need at least 10 completed matches to train and evaluate the model.")
    split_index = max(1, int(len(df) * (1 - test_size)))
    split_index = min(split_index, len(df) - 1)
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    missing_classes = set(config.RESULT_LABELS) - set(train_df["result"])
    if missing_classes:
        raise ValueError(
            "Training data does not contain all result classes. "
            f"Missing: {sorted(missing_classes)}. Add more historical matches."
        )
    return train_df, test_df


def chronological_calibration_split(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(train_df) < 18:
        return train_df, train_df.iloc[0:0].copy()
    split_index = max(1, int(len(train_df) * 0.8))
    split_index = min(split_index, len(train_df) - 1)
    base_train_df = train_df.iloc[:split_index].copy()
    calibration_df = train_df.iloc[split_index:].copy()
    if set(config.RESULT_LABELS) - set(base_train_df["result"]):
        return train_df, train_df.iloc[0:0].copy()
    return base_train_df, calibration_df


def _can_calibrate(calibration_df: pd.DataFrame) -> bool:
    if len(calibration_df) < len(config.RESULT_LABELS):
        return False
    return len(set(calibration_df["result"])) >= 2


def predict_probabilities(
    trained_model: TrainedModel,
    feature_frame: pd.DataFrame,
) -> np.ndarray:
    from src.probability import apply_probability_safety_guard

    probabilities = _predict_with_fixed_class_order(
        trained_model.pipeline,
        feature_frame[trained_model.feature_columns],
        trained_model.class_order,
    )
    return apply_probability_safety_guard(probabilities, feature_frame)


def save_trained_model(trained_model: TrainedModel) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": trained_model.pipeline,
            "feature_columns": trained_model.feature_columns,
            "class_order": trained_model.class_order,
        },
        config.LOGISTIC_MODEL_PATH,
    )
    with config.MODEL_METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(trained_model.metrics, file, indent=2)


def load_trained_model() -> TrainedModel:
    payload = joblib.load(config.LOGISTIC_MODEL_PATH)
    metrics = {}
    if config.MODEL_METRICS_PATH.exists():
        with config.MODEL_METRICS_PATH.open("r", encoding="utf-8") as file:
            metrics = json.load(file)
    return TrainedModel(
        pipeline=payload["pipeline"],
        feature_columns=payload["feature_columns"],
        class_order=payload["class_order"],
        metrics=metrics,
    )


def run_training_pipeline() -> TrainedModel:
    ensure_project_directories()
    historical = preprocess_historical_results(load_historical_results())
    elo = preprocess_elo_ratings(load_elo_ratings())
    fifa = preprocess_fifa_rankings(load_fifa_rankings())
    teams = preprocess_teams(load_teams())
    macro = {
        key: preprocess_country_macro(value)
        for key, value in load_macro_country_data().items()
    }
    odds = preprocess_odds(load_match_odds())
    features = create_training_features(
        historical,
        elo,
        fifa_rankings=fifa,
        teams=teams,
        macro=macro,
        odds=odds,
    )
    trained_model = train_logistic_regression(features)
    save_trained_model(trained_model)
    features.to_csv(config.PROCESSED_DATA_DIR / "training_features.csv", index=False)
    return trained_model


def _baseline_probabilities(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, np.ndarray]:
    baselines: dict[str, np.ndarray] = {
        "random": np.tile(np.array([1 / 3, 1 / 3, 1 / 3]), (len(test_df), 1)),
        "elo": predict_elo_baseline(test_df),
        "fifa": predict_fifa_baseline(test_df),
        "macro": predict_macro_baseline(test_df),
    }
    odds = predict_odds_baseline(test_df)
    if odds is not None:
        baselines["odds"] = odds
    boosting = fit_predict_gradient_boosting(train_df, test_df)
    if boosting is not None:
        baselines["gradient_boosting"] = boosting
    return baselines


def _model_comparison(
    y_true: pd.Series,
    logistic_probabilities: np.ndarray,
    baseline_probabilities: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    from src.evaluation import evaluate_probabilities

    rows = []
    all_models = {"calibrated_logistic": logistic_probabilities, **baseline_probabilities}
    for name, probs in all_models.items():
        metrics = evaluate_probabilities(y_true, probs, config.RESULT_LABELS, model_name=name)
        rows.append(
            {
                "model_name": name,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "top_2_accuracy": metrics["top_2_accuracy"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "calibration_error": metrics["calibration_error"],
            }
        )
    return sorted(rows, key=lambda row: (row["log_loss"], row["calibration_error"]))


def _predict_with_fixed_class_order(
    pipeline: object,
    features: pd.DataFrame,
    class_order: list[str],
) -> np.ndarray:
    raw_probabilities = pipeline.predict_proba(features)
    model_classes = _estimator_classes(pipeline)
    aligned = np.zeros((len(features), len(class_order)))
    for target_index, label in enumerate(class_order):
        if label in model_classes:
            aligned[:, target_index] = raw_probabilities[:, model_classes.index(label)]
    return aligned


def _estimator_classes(estimator: object) -> list[str]:
    if hasattr(estimator, "classes_"):
        return list(estimator.classes_)
    if hasattr(estimator, "named_steps"):
        return list(estimator.named_steps["classifier"].classes_)
    raise AttributeError("Estimator does not expose classes_.")


if __name__ == "__main__":
    model = run_training_pipeline()
    print(json.dumps(model.metrics, indent=2))
