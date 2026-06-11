from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src import config


TEAM_NAME_MAP = {
    "USA": "United States",
    "USMNT": "United States",
    "United States of America": "United States",
    "Korea Republic": "South Korea",
    "Republic of Ireland": "Ireland",
    "IR Iran": "Iran",
    "Czech Republic": "Czechia",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Ivory Coast": "Cote d'Ivoire",
    "Côte d'Ivoire": "Cote d'Ivoire",
    "Curaçao": "Curacao",
    "Cabo Verde": "Cape Verde",
    "DR Congo": "Congo DR",
    "Democratic Republic of the Congo": "Congo DR",
}


def standardize_team_name(value: object) -> str:
    if pd.isna(value):
        return ""
    name = re.sub(r"\s+", " ", str(value).strip())
    return TEAM_NAME_MAP.get(name, name)


def parse_bool(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def preprocess_historical_results(raw: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_columns(raw)
    df = _rename_if_present(
        df,
        {
            "home": "home_team",
            "away": "away_team",
            "home_goals": "home_score",
            "away_goals": "away_score",
        },
    )

    required = {"date", "home_team", "away_team", "home_score", "away_score"}
    _require_columns(df, required, "historical results")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["team_a"] = df["home_team"].map(standardize_team_name)
    df["team_b"] = df["away_team"].map(standardize_team_name)
    df["team_a_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["team_b_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df["tournament"] = _column_or_default(df, "tournament", "Unknown").fillna("Unknown")
    df["city"] = _column_or_default(df, "city", "").fillna("")
    df["country"] = _column_or_default(df, "country", "").fillna("")
    df["neutral"] = _column_or_default(df, "neutral", False).map(parse_bool)
    df["round"] = _column_or_default(df, "round", "").fillna("")

    df = df.dropna(subset=["date", "team_a", "team_b", "team_a_score", "team_b_score"])
    df = df[df["team_a"].ne("") & df["team_b"].ne("")]
    df = df[df["team_a"] != df["team_b"]]

    df["result"] = np.select(
        [
            df["team_a_score"] > df["team_b_score"],
            df["team_a_score"] == df["team_b_score"],
            df["team_a_score"] < df["team_b_score"],
        ],
        ["team_a_win", "draw", "team_b_win"],
        default="unknown",
    )
    df = df[df["result"] != "unknown"]
    return df[
        [
            "date",
            "team_a",
            "team_b",
            "team_a_score",
            "team_b_score",
            "result",
            "tournament",
            "city",
            "country",
            "neutral",
            "round",
        ]
    ].sort_values("date")


def preprocess_elo_ratings(raw: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_columns(raw)
    df = _rename_if_present(
        df,
        {
            "country": "team",
            "nation": "team",
            "rating": "elo",
            "elo_rating": "elo",
        },
    )
    _require_columns(df, {"team", "elo"}, "Elo ratings")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    else:
        # Current-only Elo snapshots are useful for future fixtures but should not
        # become a leaked feature for older training rows.
        df["date"] = pd.Timestamp.today().normalize()

    df["team"] = df["team"].map(standardize_team_name)
    df["elo"] = pd.to_numeric(df["elo"], errors="coerce")
    df = df.dropna(subset=["date", "team", "elo"])
    df = df[df["team"].ne("")]
    return df[["date", "team", "elo"]].sort_values(["team", "date"])


def preprocess_fixtures(raw: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_columns(raw)
    df = _rename_if_present(
        df,
        {
            "home_team": "team_a",
            "away_team": "team_b",
            "home": "team_a",
            "away": "team_b",
        },
    )
    _require_columns(df, {"date", "team_a", "team_b"}, "fixtures")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["team_a"] = df["team_a"].map(standardize_team_name)
    df["team_b"] = df["team_b"].map(standardize_team_name)
    df["match_id"] = _column_or_default(df, "match_id", range(1, len(df) + 1))
    df["tournament"] = _column_or_default(
        df, "tournament", "FIFA World Cup 2026"
    ).fillna("FIFA World Cup 2026")
    df["city"] = _column_or_default(df, "city", "").fillna("")
    df["country"] = _column_or_default(df, "country", "").fillna("")
    df["group"] = _column_or_default(df, "group", "").fillna("")
    df["stadium"] = _column_or_default(df, "stadium", "").fillna("")
    df["kickoff_local"] = _column_or_default(df, "kickoff_local", "").fillna("")
    df["neutral"] = _column_or_default(df, "neutral", True).map(parse_bool)
    df["round"] = _column_or_default(df, "round", "").fillna("")

    df = df.dropna(subset=["date", "team_a", "team_b"])
    df = df[df["team_a"].ne("") & df["team_b"].ne("")]
    df = df[df["team_a"] != df["team_b"]]
    return df[
        [
            "match_id",
            "date",
            "team_a",
            "team_b",
            "group",
            "tournament",
            "stadium",
            "city",
            "country",
            "kickoff_local",
            "neutral",
            "round",
        ]
    ].sort_values(["date", "match_id"])


def preprocess_fifa_rankings(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=["date", "country", "rank", "points"])
    df = _normalize_columns(raw)
    df = _rename_if_present(df, {"team": "country", "fifa_rank": "rank", "fifa_points": "points"})
    _require_columns(df, {"date", "country", "rank"}, "FIFA rankings")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["country"] = df["country"].map(standardize_team_name)
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    df["points"] = pd.to_numeric(_column_or_default(df, "points", 1200), errors="coerce")
    return df.dropna(subset=["date", "country", "rank"])[["date", "country", "rank", "points"]]


def preprocess_country_macro(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return raw
    df = _normalize_columns(raw)
    if "country" in df.columns:
        df["country"] = df["country"].map(standardize_team_name)
    return df


def preprocess_teams(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return raw
    df = _normalize_columns(raw)
    if "team" in df.columns:
        df["team"] = df["team"].map(standardize_team_name)
    return df


def preprocess_odds(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return raw
    df = _normalize_columns(raw)
    for column in ["team_a", "team_b"]:
        if column in df.columns:
            df[column] = df[column].map(standardize_team_name)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [str(col).strip().lower().replace(" ", "_") for col in normalized.columns]
    return normalized


def _rename_if_present(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    return df.rename(columns={old: new for old, new in mapping.items() if old in df.columns})


def _column_or_default(df: pd.DataFrame, column: str, default: object) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series(default, index=df.index)


def _require_columns(df: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for {label}: {missing}")
