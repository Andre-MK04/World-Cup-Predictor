import { pct1 } from "../../lib/metrics";

type Scoreline = {
  score: string;
  probability: number;
};

export function ScorelineMatrix({ scorelines = [] }: { scorelines?: Scoreline[] }) {
  if (!scorelines.length) return null;
  return (
    <div className="grid grid-cols-5 gap-2">
      {scorelines.map((row) => (
        <div key={row.score} className="rounded-lg border border-white/10 bg-cupBlue/15 p-2 text-center">
          <div className="text-sm font-black">{row.score}</div>
          <div className="text-xs text-white/58">{pct1(row.probability)}</div>
        </div>
      ))}
    </div>
  );
}
