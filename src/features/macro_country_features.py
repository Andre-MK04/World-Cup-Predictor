from __future__ import annotations

import numpy as np
import pandas as pd


def macro_features(team_a: str, team_b: str, macro: dict[str, pd.DataFrame]) -> dict[str, float | str]:
    population = macro.get("population", pd.DataFrame())
    development = macro.get("development", pd.DataFrame())
    climate = macro.get("climate", pd.DataFrame())

    pop_a = _row(population, team_a)
    pop_b = _row(population, team_b)
    dev_a = _row(development, team_a)
    dev_b = _row(development, team_b)
    climate_a = _row(climate, team_a)
    climate_b = _row(climate, team_b)

    population_a = _num(pop_a, "population")
    population_b = _num(pop_b, "population")
    area_a = _num(pop_a, "area_km2")
    area_b = _num(pop_b, "area_km2")
    density_a = _num(pop_a, "population_density")
    density_b = _num(pop_b, "population_density")
    hdi_a = _num(dev_a, "hdi")
    hdi_b = _num(dev_b, "hdi")
    gdp_a = _num(dev_a, "gdp_per_capita")
    gdp_b = _num(dev_b, "gdp_per_capita")
    temp_a = _num(climate_a, "average_temperature")
    temp_b = _num(climate_b, "average_temperature")
    zone_a = str(climate_a.get("climate_zone", "")) if climate_a is not None else ""
    zone_b = str(climate_b.get("climate_zone", "")) if climate_b is not None else ""

    return {
        "population_team_a": population_a,
        "population_team_b": population_b,
        "population_diff": population_a - population_b,
        "log_population_team_a": np.log1p(population_a),
        "log_population_team_b": np.log1p(population_b),
        "log_population_diff": np.log1p(population_a) - np.log1p(population_b),
        "area_km2_team_a": area_a,
        "area_km2_team_b": area_b,
        "area_diff": area_a - area_b,
        "population_density_team_a": density_a,
        "population_density_team_b": density_b,
        "population_density_diff": density_a - density_b,
        "hdi_team_a": hdi_a,
        "hdi_team_b": hdi_b,
        "hdi_diff": hdi_a - hdi_b,
        "gdp_per_capita_team_a": gdp_a,
        "gdp_per_capita_team_b": gdp_b,
        "gdp_per_capita_diff": gdp_a - gdp_b,
        "average_temperature_team_a": temp_a,
        "average_temperature_team_b": temp_b,
        "average_temperature_diff": temp_a - temp_b,
        "climate_zone_team_a": zone_a,
        "climate_zone_team_b": zone_b,
        "same_climate_zone": int(zone_a != "" and zone_a == zone_b),
    }


def _row(frame: pd.DataFrame, country: str) -> pd.Series | None:
    if frame.empty or "country" not in frame.columns:
        return None
    rows = frame[frame["country"] == country]
    if rows.empty:
        return None
    return rows.iloc[-1]


def _num(row: pd.Series | None, column: str) -> float:
    if row is None or column not in row or pd.isna(row[column]):
        return 0.0
    return float(row[column])
