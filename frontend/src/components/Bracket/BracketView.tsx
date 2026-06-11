import type { KnockoutMatch } from "../../lib/types";

export function BracketView({ matches }: { matches: KnockoutMatch[] }) {
  const rounds = Array.from(
    matches.reduce((map, match) => {
      map.set(match.round, [...(map.get(match.round) ?? []), match]);
      return map;
    }, new Map<string, KnockoutMatch[]>()),
  );

  return (
    <div className="grid gap-4 xl:grid-cols-2">
      {rounds.map(([round, roundMatches]) => (
        <div key={round} className="glass rounded-2xl p-5">
          <h3 className="mb-3 text-xl font-black">{round}</h3>
          <div className="space-y-3">
            {roundMatches.map((match) => (
              <div key={match.match_id} className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
                <div className="text-xs text-white/45">Match {match.match_id} - {match.date}</div>
                <div className="mt-1 font-semibold">
                  {match.team_a_slot} <span className="text-white/35">vs</span> {match.team_b_slot}
                </div>
                {match.stadium ? <div className="mt-1 text-sm text-white/45">{match.stadium}</div> : null}
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
