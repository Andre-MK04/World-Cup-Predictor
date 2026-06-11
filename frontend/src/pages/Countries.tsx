import type { DashboardData } from "../App";
import { CountryRanking } from "../components/Countries/CountryRanking";
import { countrySummary, pct1 } from "../lib/metrics";

export function Countries({ data }: { data: DashboardData }) {
  const summary = countrySummary(data.predictions);
  const topGroup = [...summary].sort((a, b) => b.topGroupProxy - a.topGroupProxy).slice(0, 8);

  return (
    <div className="space-y-5">
      <div className="grid gap-4 lg:grid-cols-[1fr_380px]">
        <div className="glass rounded-2xl p-5">
          <h2 className="text-2xl font-black">Country ranking</h2>
          <p className="mt-2 text-sm text-white/58">
            Ranked by projected group expected points. Topping-group values are a rough proxy until the tournament simulator is added.
          </p>
        </div>
        <div className="glass rounded-2xl p-5">
          <h3 className="mb-3 font-bold">Top group proxy</h3>
          <div className="space-y-2">
            {topGroup.map((row) => (
              <div key={row.country} className="flex justify-between text-sm">
                <span>{row.country}</span>
                <span className="text-cupGold">{pct1(Math.min(row.topGroupProxy, 1))}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="glass rounded-2xl p-5">
        <h2 className="mb-3 text-xl font-black">Tournament win ranking</h2>
        <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
          {data.winners.slice(0, 12).map((row) => (
            <div key={row.country} className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
              <div className="font-bold">{row.rank}. {row.country}</div>
              <div className="text-sm text-cupGold">Win WC {pct1(row.prob_win_world_cup)}</div>
              <div className="text-xs text-white/45">Exit: {row.most_likely_exit_stage}</div>
            </div>
          ))}
        </div>
      </div>
      <CountryRanking predictions={data.predictions} teams={data.teams} />
    </div>
  );
}
