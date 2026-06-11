export type Prediction = {
  match_id: number;
  date: string;
  team_a: string;
  team_b: string;
  group?: string;
  round?: string;
  stadium?: string;
  city?: string;
  country?: string;
  kickoff_local?: string;
  p_team_a_win: number;
  p_draw: number;
  p_team_b_win: number;
  expected_goals_team_a_raw?: number;
  expected_goals_team_b_raw?: number;
  expected_goals_team_a_adjusted?: number;
  expected_goals_team_b_adjusted?: number;
  expected_goals_team_a?: number;
  expected_goals_team_b?: number;
  expected_total_goals?: number;
  most_likely_score?: string;
  most_likely_single_scoreline?: string;
  most_likely_scoreline_probability?: number;
  top_5_scorelines?: Array<{ score: string; probability: number }>;
  over_2_5_probability?: number;
  under_2_5_probability?: number;
  p_over_2_5_goals?: number;
  p_under_2_5_goals?: number;
  both_teams_to_score_probability?: number;
  p_both_teams_to_score?: number;
  recent_attack_team_a?: number;
  recent_attack_team_b?: number;
  recent_defensive_weakness_team_a?: number;
  recent_defensive_weakness_team_b?: number;
  team_a_attack_vs_team_b_defense?: number;
  team_b_attack_vs_team_a_defense?: number;
  scoreline_model_warnings?: string[] | string;
  p_team_a_win_logistic?: number;
  p_draw_logistic?: number;
  p_team_b_win_logistic?: number;
  p_team_a_win_poisson?: number;
  p_draw_poisson?: number;
  p_team_b_win_poisson?: number;
  p_team_a_win_final?: number;
  p_draw_final?: number;
  p_team_b_win_final?: number;
  final_model_used?: string;
  predicted_result: "team_a_win" | "draw" | "team_b_win";
  confidence: number;
  predicted_winner_country: string;
  predicted_winner_probability: number;
  confidence_label: string;
  model_explanation: string;
  display_prediction: Record<string, number>;
};

export type BacktestPrediction = Prediction & {
  actual_team_a_score: number;
  actual_team_b_score: number;
  actual_result: "team_a_win" | "draw" | "team_b_win";
  correct: boolean;
  opening_fixture: boolean;
};

export type BacktestGroupSimulation = {
  country: string;
  group: string;
  avg_group_points_simulated: number;
  prob_win_group: number;
  prob_qualify_round_of_16: number;
  projected_qualified: boolean;
  actual_group_points: number;
  actual_goal_difference: number;
  actual_group_rank: number;
  actual_qualified_round_of_16: boolean;
  qualified_projection_correct: boolean;
};

export type BacktestMetrics = {
  model_name: string;
  accuracy: number;
  balanced_accuracy: number;
  top_2_accuracy: number;
  log_loss: number;
  brier_score: number;
  calibration_error: number;
  matches_evaluated: number;
  opening_fixtures_evaluated: number;
  pre_tournament_historical_rows: number;
  cutoff_date: string;
  model_note: string;
  leakage_rule: string;
  class_distribution?: Record<string, { actual: number; predicted: number }>;
  opening_fixture_metrics: {
    accuracy: number;
    balanced_accuracy: number;
    top_2_accuracy: number;
    log_loss: number;
    brier_score: number;
    calibration_error: number;
  };
  group_stage_simulation: {
    simulations: number;
    qualification_projection_accuracy: number;
    group_winner_projection_accuracy: number;
    projected_group_winners: Array<{
      group: string;
      country: string;
      prob_win_group: number;
    }>;
  };
  data_limitations?: string[];
};

export type Team = {
  team: string;
  group: string;
  confederation: string;
  is_host: boolean | string;
  flag_code: string;
  primary_color: string;
  secondary_color: string;
};

export type ModelMetrics = {
  log_loss?: number;
  accuracy?: number;
  multiclass_brier_score?: number;
  train_rows?: number;
  test_rows?: number;
  model_type?: string;
  split_date_min_test?: string;
  feature_columns?: string[];
  model_comparison?: Array<{
    model_name: string;
    accuracy: number;
    balanced_accuracy: number;
    top_2_accuracy: number;
    log_loss: number;
    brier_score: number;
    calibration_error: number;
  }>;
  calibration?: {
    status?: string;
    curve?: Array<{
      confidence_lower: number;
      confidence_upper: number;
      count: number;
      mean_confidence: number;
      empirical_accuracy: number;
    }>;
  };
  probability_guardrail?: {
    floor: number;
    ceiling: number;
    football_prior: number[];
    prior_blend_weight: number;
    note: string;
  };
};

export type GoalModelMetrics = {
  goal_model: string;
  mae_team_a_goals: number;
  mae_team_b_goals: number;
  exact_score_accuracy: number;
  result_accuracy_from_poisson: number;
  draw_recall: number;
  draw_precision: number;
  average_predicted_draw_probability: number;
  result_log_loss: number;
  result_brier_score: number;
  train_rows?: number;
  test_rows?: number;
  result_model_comparison?: Array<{
    model_name: string;
    result_accuracy: number;
    result_log_loss: number;
    result_brier_score: number;
    draw_recall: number;
    draw_precision: number;
    average_draw_probability: number;
  }>;
  ensemble_selection?: {
    selected_for_final_predictions: boolean;
    rule: string;
    weights: Record<string, number>;
  };
  score_matrix_warnings?: Array<{ level: string; message: string; row?: number }>;
};

export type KnockoutMatch = {
  match_id: number;
  date: string;
  round: string;
  team_a_slot: string;
  team_b_slot: string;
  stadium?: string;
  city?: string;
  country?: string;
};

export type Warning = {
  level: string;
  match_id: number | null;
  message: string;
};

export type TournamentSummary = {
  country: string;
  group: string;
  avg_group_points: number;
  prob_reach_round_of_32: number;
  prob_reach_round_of_16: number;
  prob_reach_quarterfinal: number;
  prob_reach_semifinal: number;
  prob_reach_final: number;
  prob_win_world_cup: number;
  most_common_exit_stage: string;
  average_finish_position: number;
};

export type WinnerProbability = TournamentSummary & {
  rank: number;
  most_likely_exit_stage: string;
  model_confidence_note: string;
};

export type CountryPathStage = {
  stage: string;
  opponents?: string[];
  expected_points?: number;
  prob_advance?: number;
  most_likely_opponent?: string;
  probability_of_facing_opponent?: number;
  prob_reach_stage?: number;
  prob_win_stage?: number;
};

export type CountryPath = {
  prob_win_world_cup: number;
  prob_reach_final: number;
  prob_reach_semifinal: number;
  prob_reach_quarterfinal: number;
  most_likely_path: CountryPathStage[];
};

export type DataQualityReport = {
  summary: Record<string, number>;
  warnings: string[];
  missing: Record<string, string[]>;
  duplicates: Record<string, number>;
  leakage_checks: Record<string, number | string>;
};
