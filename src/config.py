from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"

HISTORICAL_RESULTS_PATH = RAW_DATA_DIR / "historical_results.csv"
ELO_RATINGS_PATH = RAW_DATA_DIR / "elo_ratings.csv"
FIXTURES_2026_PATH = RAW_DATA_DIR / "fixtures_2026.csv"
WORLD_CUP_2022_GROUP_STAGE_PATH = RAW_DATA_DIR / "world_cup_2022_group_stage.csv"
TEAMS_2026_PATH = RAW_DATA_DIR / "teams_2026.csv"
KNOCKOUT_SCHEDULE_2026_PATH = RAW_DATA_DIR / "knockout_schedule_2026.csv"
MATCH_CONTEXT_2026_PATH = RAW_DATA_DIR / "match_context_2026.csv"
PLAYERS_2026_PATH = RAW_DATA_DIR / "players_2026.csv"
LINEUPS_2026_PATH = RAW_DATA_DIR / "lineups_2026.csv"
OPPONENT_HISTORY_2026_PATH = RAW_DATA_DIR / "opponent_history_2026.csv"
COUNTRY_MACRO_DIR = RAW_DATA_DIR / "country_macro"
POPULATION_PATH = COUNTRY_MACRO_DIR / "population.csv"
DEVELOPMENT_PATH = COUNTRY_MACRO_DIR / "development.csv"
CLIMATE_PATH = COUNTRY_MACRO_DIR / "climate.csv"
FIFA_RANKINGS_PATH = COUNTRY_MACRO_DIR / "fifa_rankings.csv"
ODDS_DIR = RAW_DATA_DIR / "odds"
MATCH_ODDS_PATH = ODDS_DIR / "match_odds.csv"

PREDICTIONS_PATH = OUTPUTS_DIR / "predictions.csv"
PREDICTIONS_JSON_PATH = OUTPUTS_DIR / "predictions.json"
SANITY_WARNINGS_PATH = OUTPUTS_DIR / "prediction_warnings.json"
MODEL_METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"
GOAL_MODEL_METRICS_PATH = OUTPUTS_DIR / "goal_model_metrics.json"
GOAL_MODEL_DIAGNOSTICS_PATH = OUTPUTS_DIR / "goal_model_diagnostics.json"
SCORELINE_PREDICTIONS_PATH = OUTPUTS_DIR / "scoreline_predictions.csv"
BACKTEST_2022_PREDICTIONS_PATH = OUTPUTS_DIR / "backtest_2022_predictions.csv"
BACKTEST_2022_METRICS_PATH = OUTPUTS_DIR / "backtest_2022_metrics.json"
BACKTEST_2022_GROUP_SIMULATION_PATH = OUTPUTS_DIR / "backtest_2022_group_simulation.csv"
LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_model.joblib"
POISSON_GOAL_MODEL_PATH = MODELS_DIR / "poisson_goal_model.joblib"
FRONTEND_DATA_DIR = PROJECT_ROOT / "frontend" / "public" / "data"

RANDOM_STATE = 42
TEST_SIZE = 0.2
DEFAULT_ELO = 1500.0
PROBABILITY_FLOOR = 0.03
PROBABILITY_CEILING = 0.85
DRAW_PROBABILITY_FLOOR = 0.16
HIGH_CONFIDENCE_WARNING_THRESHOLD = 0.90
FOOTBALL_CLASS_PRIOR = [0.39, 0.27, 0.34]
PRIOR_BLEND_WEIGHT = 0.25
ELITE_ELO_THRESHOLD = 1850.0
DEFAULT_SIMULATIONS = 10000
ENSEMBLE_WEIGHTS_WITHOUT_ODDS = {
    "logistic": 0.60,
    "poisson": 0.25,
    "elo": 0.15,
}
ENSEMBLE_WEIGHTS_WITH_ODDS = {
    "logistic": 0.50,
    "poisson": 0.25,
    "elo": 0.15,
    "odds": 0.10,
}
MODEL_WEIGHTS = {
    "logistic": 0.60,
    "poisson_goals": 0.40,
}
EXPECTED_GOALS_MIN = 0.05
EXPECTED_GOALS_MAX = 5.00
EXPECTED_GOALS_PRIOR_BLEND_WEIGHT = 0.60
GOAL_SHRINKAGE_STRENGTH = 5.0
GOAL_HISTORY_FULL_RELIABILITY_MATCHES = 10.0
GOAL_ELO_ATTACK_PRIOR_WEIGHT = 0.38
GOAL_FIFA_ATTACK_PRIOR_WEIGHT = 0.18
GOAL_ELO_DEFENSE_PRIOR_WEIGHT = 0.34
GOAL_FIFA_DEFENSE_PRIOR_WEIGHT = 0.14
ADJUSTED_EXPECTED_GOALS_MIN = 0.15
ADJUSTED_EXPECTED_GOALS_MAX = 4.50
GOAL_MODEL_BASE_WEIGHT = 0.45
RECENT_GOAL_XG_WEIGHT = 0.55
TOTAL_GOALS_MODEL_WEIGHT = 0.55
TOTAL_GOALS_RECENT_WEIGHT = 0.45
DIXON_COLES_RHO = -0.05
ENABLE_DIXON_COLES = False
SCORE_MATRIX_MAX_GOALS = 6

HOST_TEAMS = {"Canada", "Mexico", "United States", "USA"}
HOST_COUNTRIES = {
    "Canada",
    "Mexico",
    "United States",
    "United States of America",
    "USA",
}

RESULT_LABELS = ["team_a_win", "draw", "team_b_win"]

FEATURE_COLUMNS = [
    "elo_team_a",
    "elo_team_b",
    "elo_diff",
    "fifa_rank_team_a",
    "fifa_rank_team_b",
    "fifa_rank_diff",
    "fifa_points_team_a",
    "fifa_points_team_b",
    "fifa_points_diff",
    "recent_form_team_a_last_5",
    "recent_form_team_b_last_5",
    "recent_form_diff_last_5",
    "weighted_form_team_a_last_5",
    "weighted_form_team_b_last_5",
    "weighted_form_diff_last_5",
    "recent_form_team_a_last_10",
    "recent_form_team_b_last_10",
    "recent_form_diff_last_10",
    "goals_scored_last_10_team_a",
    "goals_scored_last_10_team_b",
    "goals_conceded_last_10_team_a",
    "goals_conceded_last_10_team_b",
    "goal_difference_last_10_team_a",
    "goal_difference_last_10_team_b",
    "goal_difference_last_10_diff",
    "goals_for_last_5_team_a",
    "goals_for_last_5_team_b",
    "goals_against_last_5_team_a",
    "goals_against_last_5_team_b",
    "clean_sheets_last_10_team_a",
    "clean_sheets_last_10_team_b",
    "failed_to_score_last_10_team_a",
    "failed_to_score_last_10_team_b",
    "win_rate_last_10_team_a",
    "win_rate_last_10_team_b",
    "win_rate_last_5_team_a",
    "win_rate_last_5_team_b",
    "win_rate_diff_last_5",
    "draw_rate_last_10_team_a",
    "draw_rate_last_10_team_b",
    "draw_rate_last_5_team_a",
    "draw_rate_last_5_team_b",
    "loss_rate_last_10_team_a",
    "loss_rate_last_10_team_b",
    "loss_rate_last_5_team_a",
    "loss_rate_last_5_team_b",
    "loss_rate_diff_last_5",
    "average_goal_difference_last_10_team_a",
    "average_goal_difference_last_10_team_b",
    "h2h_matches_last_5",
    "h2h_team_a_wins_last_5",
    "h2h_team_b_wins_last_5",
    "h2h_draws_last_5",
    "h2h_points_per_match_team_a_last_5",
    "h2h_points_per_match_team_b_last_5",
    "h2h_points_per_match_diff_last_5",
    "h2h_goal_diff_team_a_last_5",
    "h2h_last_match_team_a_points",
    "h2h_last_match_goal_diff_team_a",
    "tournament_importance",
    "is_neutral_venue",
    "home_advantage",
    "host_country_advantage",
    "is_host_team_a",
    "is_host_team_b",
    "same_continent_match",
    "travel_distance_if_available",
    "knockout_match",
    "group_stage_match",
    "rest_days_team_a",
    "rest_days_team_b",
    "rest_days_diff",
    "population_diff",
    "log_population_diff",
    "area_diff",
    "population_density_diff",
    "hdi_diff",
    "gdp_per_capita_diff",
    "average_temperature_diff",
    "same_climate_zone",
    "squad_market_value_diff",
    "average_player_value_diff",
    "top_5_leagues_player_diff",
    "odds_implied_prob_team_a",
    "odds_implied_prob_draw",
    "odds_implied_prob_team_b",
    "odds_favorite_probability",
]
