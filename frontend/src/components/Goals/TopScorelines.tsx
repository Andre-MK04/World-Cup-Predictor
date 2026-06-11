import { pct1 } from "../../lib/metrics";

type Scoreline = {
  score: string;
  probability: number;
};

export function TopScorelines({ scorelines = [] }: { scorelines?: Scoreline[] }) {
  if (!scorelines.length) return null;
  const top = Math.max(...scorelines.map((row) => row.probability));
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
      <div className="mb-3 text-xs uppercase tracking-[0.16em] text-white/42">Top scorelines</div>
      <div className="space-y-2">
        {scorelines.map((row) => (
          <div key={row.score} className="grid grid-cols-[44px_1fr_52px] items-center gap-3 text-sm">
            <div className="font-bold text-white">{row.score}</div>
            <div className="h-2 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-cupGold"
                style={{ width: `${(row.probability / top) * 100}%` }}
              />
            </div>
            <div className="text-right text-white/64">{pct1(row.probability)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
