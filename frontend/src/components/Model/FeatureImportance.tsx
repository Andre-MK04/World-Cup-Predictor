const features = [
  "elo_diff",
  "recent_form_diff_last_5",
  "recent_form_diff_last_10",
  "goals_scored_last_10_team_a",
  "goals_conceded_last_10_team_b",
  "goal_difference_last_10_diff",
  "is_neutral_venue",
  "is_host_team_a",
  "is_host_team_b",
  "tournament_importance",
  "rest_days_team_a",
  "rest_days_team_b",
];

export function FeatureImportance() {
  return (
    <div className="glass rounded-2xl p-5">
      <h3 className="mb-3 text-lg font-bold">Features Used</h3>
      <div className="flex flex-wrap gap-2">
        {features.map((feature) => (
          <span key={feature} className="rounded-full border border-white/10 bg-white/8 px-3 py-1 text-sm text-white/68">
            {feature}
          </span>
        ))}
      </div>
    </div>
  );
}
