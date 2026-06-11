from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class PoissonExpectedGoalsModel:
    """Modular Poisson xG baseline for later comparison with logistic regression."""

    def __init__(self, alpha: float = 0.1, max_iter: int = 1000) -> None:
        numeric_features = ["elo_diff", "neutral", "is_host_team_a", "is_host_team_b"]
        categorical_features = ["team", "opponent", "tournament"]
        self.pipeline = Pipeline(
            steps=[
                (
                    "features",
                    ColumnTransformer(
                        transformers=[
                            ("numeric", StandardScaler(), numeric_features),
                            (
                                "categorical",
                                OneHotEncoder(handle_unknown="ignore"),
                                categorical_features,
                            ),
                        ]
                    ),
                ),
                ("model", PoissonRegressor(alpha=alpha, max_iter=max_iter)),
            ]
        )

    def fit(self, match_features: pd.DataFrame) -> "PoissonExpectedGoalsModel":
        long_frame = self._to_team_goal_rows(match_features)
        self.pipeline.fit(long_frame, long_frame["goals"])
        return self

    def predict_expected_goals(self, match_features: pd.DataFrame) -> pd.DataFrame:
        rows = self._to_prediction_rows(match_features)
        rows["expected_goals"] = self.pipeline.predict(rows)
        return rows.pivot(index="match_index", columns="side", values="expected_goals").rename_axis(None)

    def predict_outcome_probabilities(
        self,
        match_features: pd.DataFrame,
        max_goals: int = 6,
    ) -> pd.DataFrame:
        expected_goals = self.predict_expected_goals(match_features)
        records = []
        for match_index, row in expected_goals.iterrows():
            score_matrix = scoreline_probability_matrix(row["team_a"], row["team_b"], max_goals)
            records.append(
                {
                    "match_index": match_index,
                    "p_team_a_win": float(np.tril(score_matrix, -1).sum()),
                    "p_draw": float(np.trace(score_matrix)),
                    "p_team_b_win": float(np.triu(score_matrix, 1).sum()),
                }
            )
        return pd.DataFrame(records)

    @staticmethod
    def _to_team_goal_rows(match_features: pd.DataFrame) -> pd.DataFrame:
        rows = PoissonExpectedGoalsModel._to_prediction_rows(match_features)
        goals_a = match_features["team_a_score"].to_numpy()
        goals_b = match_features["team_b_score"].to_numpy()
        rows["goals"] = np.ravel(np.column_stack([goals_a, goals_b]))
        return rows.dropna(subset=["goals"])

    @staticmethod
    def _to_prediction_rows(match_features: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for match_index, match in match_features.reset_index(drop=True).iterrows():
            common = {
                "match_index": match_index,
                "tournament": match.get("tournament", "Unknown"),
                "neutral": match.get("neutral", 0),
            }
            rows.append(
                {
                    **common,
                    "side": "team_a",
                    "team": match["team_a"],
                    "opponent": match["team_b"],
                    "elo_diff": match["elo_diff"],
                    "is_host_team_a": match.get("is_host_team_a", 0),
                    "is_host_team_b": match.get("is_host_team_b", 0),
                }
            )
            rows.append(
                {
                    **common,
                    "side": "team_b",
                    "team": match["team_b"],
                    "opponent": match["team_a"],
                    "elo_diff": -match["elo_diff"],
                    "is_host_team_a": match.get("is_host_team_b", 0),
                    "is_host_team_b": match.get("is_host_team_a", 0),
                }
            )
        return pd.DataFrame(rows)


def scoreline_probability_matrix(
    expected_goals_a: float,
    expected_goals_b: float,
    max_goals: int = 6,
) -> np.ndarray:
    goals = np.arange(max_goals + 1)
    probs_a = poisson.pmf(goals, expected_goals_a)
    probs_b = poisson.pmf(goals, expected_goals_b)
    matrix = np.outer(probs_a, probs_b)
    return matrix / matrix.sum()
