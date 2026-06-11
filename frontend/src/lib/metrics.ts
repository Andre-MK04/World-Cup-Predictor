import type { Prediction, Team } from "./types";

export function pct(value: number): string {
  return `${Math.round(value * 100)}%`;
}

export function pct1(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function confidenceTone(confidence: number): string {
  if (confidence < 0.45) return "Very uncertain";
  if (confidence < 0.6) return "Moderate";
  if (confidence < 0.75) return "Strong";
  return "Very strong";
}

export function teamColor(teams: Team[], country: string, fallback = "#2f7cff") {
  return teams.find((team) => team.team === country)?.primary_color ?? fallback;
}

export function countryRows(predictions: Prediction[]) {
  return predictions.flatMap((match) => [
    {
      country: match.team_a,
      opponent: match.team_b,
      group: match.group ?? "",
      match_id: match.match_id,
      date: match.date,
      pWin: match.p_team_a_win,
      pDraw: match.p_draw,
      pLoss: match.p_team_b_win,
      expectedPoints: 3 * match.p_team_a_win + match.p_draw,
    },
    {
      country: match.team_b,
      opponent: match.team_a,
      group: match.group ?? "",
      match_id: match.match_id,
      date: match.date,
      pWin: match.p_team_b_win,
      pDraw: match.p_draw,
      pLoss: match.p_team_a_win,
      expectedPoints: 3 * match.p_team_b_win + match.p_draw,
    },
  ]);
}

export function countrySummary(predictions: Prediction[]) {
  const rows = countryRows(predictions);
  const byCountry = new Map<string, typeof rows>();
  rows.forEach((row) => {
    byCountry.set(row.country, [...(byCountry.get(row.country) ?? []), row]);
  });

  return Array.from(byCountry.entries())
    .map(([country, countryMatches]) => {
      const expectedPoints = countryMatches.reduce((sum, row) => sum + row.expectedPoints, 0);
      const avgWin = countryMatches.reduce((sum, row) => sum + row.pWin, 0) / countryMatches.length;
      const avgStrength = countryMatches.reduce((sum, row) => sum + Math.max(row.pWin, row.pDraw, row.pLoss), 0) / countryMatches.length;
      return {
        country,
        group: countryMatches[0]?.group ?? "",
        matches: countryMatches.length,
        expectedPoints,
        avgWin,
        avgStrength,
        topGroupProxy: expectedPoints / 9,
      };
    })
    .sort((a, b) => b.expectedPoints - a.expectedPoints);
}

export function groupTables(predictions: Prediction[]) {
  const summary = countrySummary(predictions);
  const groups = new Map<string, typeof summary>();
  summary.forEach((row) => {
    groups.set(row.group, [...(groups.get(row.group) ?? []), row]);
  });
  return Array.from(groups.entries()).map(([group, rows]) => ({
    group,
    rows: rows.sort((a, b) => b.expectedPoints - a.expectedPoints),
  }));
}
