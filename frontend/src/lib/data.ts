import type {
  BacktestGroupSimulation,
  BacktestMetrics,
  BacktestPrediction,
  CountryPath,
  DataQualityReport,
  GoalModelMetrics,
  KnockoutMatch,
  ModelMetrics,
  Prediction,
  Team,
  TournamentSummary,
  Warning,
  WinnerProbability,
} from "./types";

async function loadJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`Failed to load ${path}`);
  }
  return response.json() as Promise<T>;
}

export async function loadDashboardData() {
  const [
    predictions,
    teams,
    metrics,
    goalMetrics,
    knockout,
    warnings,
    simulation,
    winners,
    paths,
    dataQuality,
    backtest2022Predictions,
    backtest2022Metrics,
    backtest2022Groups,
  ] = await Promise.all([
    loadJson<Prediction[]>("/data/predictions.json"),
    loadJson<Team[]>("/data/teams.json"),
    loadJson<ModelMetrics>("/data/model_metrics.json"),
    loadJson<GoalModelMetrics>("/data/goal_model_metrics.json"),
    loadJson<KnockoutMatch[]>("/data/knockout.json"),
    loadJson<Warning[]>("/data/prediction_warnings.json"),
    loadJson<TournamentSummary[]>("/data/tournament_simulation_summary.json"),
    loadJson<WinnerProbability[]>("/data/world_cup_winner_probabilities.json"),
    loadJson<Record<string, CountryPath>>("/data/country_paths.json"),
    loadJson<DataQualityReport>("/data/data_quality_report.json"),
    loadJson<BacktestPrediction[]>("/data/backtest_2022_predictions.json"),
    loadJson<BacktestMetrics>("/data/backtest_2022_metrics.json"),
    loadJson<BacktestGroupSimulation[]>("/data/backtest_2022_group_simulation.json"),
  ]);

  return {
    predictions,
    teams,
    metrics,
    goalMetrics,
    knockout,
    warnings,
    simulation,
    winners,
    paths,
    dataQuality,
    backtest2022: {
      predictions: backtest2022Predictions,
      metrics: backtest2022Metrics,
      groups: backtest2022Groups,
    },
  };
}
