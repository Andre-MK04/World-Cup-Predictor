const LABELS: Record<string, string> = {
  too_many_1_1_predictions: "1-1 appears too often",
  low_score_topline_collapse: "Low-score top-line cluster",
  expected_goals_too_uniform: "Expected totals too uniform",
  over_under_display_confusion: "Top score and goal total differ",
  favorite_still_gets_draw_top_scoreline: "Favorite has draw top score",
  too_many_draws: "Draw rate warning",
};

type Props = {
  warnings?: string[] | string;
};

export function ScorelineWarningBadge({ warnings }: Props) {
  const normalized = normalizeWarnings(warnings);
  if (!normalized.length) return null;

  return (
    <div className="flex flex-wrap gap-2">
      {normalized.map((warning) => (
        <span
          key={warning}
          className="rounded-full border border-cupGold/30 bg-cupGold/10 px-2.5 py-1 text-xs font-bold text-cupGold"
          title={warning}
        >
          {LABELS[warning] ?? warning.replaceAll("_", " ")}
        </span>
      ))}
    </div>
  );
}

function normalizeWarnings(warnings?: string[] | string) {
  if (!warnings) return [];
  if (Array.isArray(warnings)) return warnings.filter(Boolean);
  try {
    const parsed = JSON.parse(warnings.replaceAll("'", '"'));
    return Array.isArray(parsed) ? parsed.filter(Boolean) : [];
  } catch {
    return warnings
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
  }
}
