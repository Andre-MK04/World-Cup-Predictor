import type { Prediction, Team } from "../../lib/types";
import { MatchCard } from "./MatchCard";

export function MatchList({ matches, teams }: { matches: Prediction[]; teams: Team[] }) {
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      {matches.map((match) => (
        <MatchCard key={match.match_id} match={match} teams={teams} />
      ))}
    </div>
  );
}
