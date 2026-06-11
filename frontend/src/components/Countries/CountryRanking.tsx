import type { Prediction, Team } from "../../lib/types";
import { countrySummary } from "../../lib/metrics";
import { CountryCard } from "./CountryCard";

export function CountryRanking({ predictions, teams }: { predictions: Prediction[]; teams: Team[] }) {
  const rows = countrySummary(predictions);
  return (
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
      {rows.map((row) => (
        <CountryCard
          key={row.country}
          {...row}
          team={teams.find((team) => team.team === row.country)}
        />
      ))}
    </div>
  );
}
