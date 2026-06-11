from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src import config


def build_gradient_boosting_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=80,
                    learning_rate=0.05,
                    l2_regularization=1.0,
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_predict_gradient_boosting(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray | None:
    if len(train_df) < 40:
        return None
    model = build_gradient_boosting_pipeline()
    model.fit(train_df[config.FEATURE_COLUMNS], train_df["result"])
    raw = model.predict_proba(test_df[config.FEATURE_COLUMNS])
    classes = list(model.named_steps["classifier"].classes_)
    aligned = np.zeros((len(test_df), len(config.RESULT_LABELS)))
    for idx, label in enumerate(config.RESULT_LABELS):
        if label in classes:
            aligned[:, idx] = raw[:, classes.index(label)]
    return aligned
