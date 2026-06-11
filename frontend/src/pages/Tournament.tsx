import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { DashboardData } from "../App";
import { pct1 } from "../lib/metrics";

export function Tournament({ data }: { data: DashboardData }) {
  const [country, setCountry] = useState(data.winners[0]?.country ?? "");
  const selectedPath = data.paths[country];
  const top = data.winners.slice(0, 12);
  const mostLikelyFinalists = data.winners.slice(0, 2).map((row) => row.country).join(" vs ");
  const darkHorses = data.winners
    .filter((row) => row.prob_win_world_cup > 0.015 && row.prob_reach_round_of_32 < 0.68)
    .slice(0, 5);
  const volatile = useMemo(
    () =>
      [...data.winners]
        .sort((a, b) => (b.prob_reach_round_of_32 - b.prob_win_world_cup) - (a.prob_reach_round_of_32 - a.prob_win_world_cup))
        .slice(0, 5),
    [data.winners],
  );

  return (
    <div className="space-y-5">
      <div className="grid gap-4 md:grid-cols-4">
        <Tile label="Simulated winner" value={data.winners[0]?.country ?? "n/a"} detail={pct1(data.winners[0]?.prob_win_world_cup ?? 0)} />
        <Tile label="Most likely final" value={mostLikelyFinalists || "n/a"} />
        <Tile label="Dark horse" value={darkHorses[0]?.country ?? "n/a"} detail={darkHorses[0] ? pct1(darkHorses[0].prob_win_world_cup) : ""} />
        <Tile label="Countries" value={String(data.winners.length)} detail="10,000 simulations" />
      </div>

      <div className="grid gap-5 xl:grid-cols-[1fr_420px]">
        <div className="glass rounded-2xl p-5">
          <h2 className="mb-4 text-2xl font-black">World Cup winner probabilities</h2>
          <div className="h-[430px]">
            <ResponsiveContainer>
              <BarChart data={top} layout="vertical">
                <CartesianGrid stroke="rgba(255,255,255,.08)" horizontal={false} />
                <XAxis type="number" tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`} stroke="rgba(255,255,255,.55)" />
                <YAxis type="category" dataKey="country" width={100} stroke="rgba(255,255,255,.55)" />
                <Tooltip formatter={(value: number) => pct1(value)} contentStyle={{ background: "#101827", border: "1px solid rgba(255,255,255,.16)" }} />
                <Bar dataKey="prob_win_world_cup" fill="#ffd166" radius={[0, 8, 8, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass rounded-2xl p-5">
          <h2 className="mb-4 text-xl font-black">Country path explorer</h2>
          <select value={country} onChange={(event) => setCountry(event.target.value)} className="mb-4 w-full rounded-xl border border-white/10 bg-white/8 px-4 py-3 text-white outline-none">
            {data.winners.map((row) => (
              <option key={row.country}>{row.country}</option>
            ))}
          </select>
          {selectedPath ? (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <Mini label="Win WC" value={pct1(selectedPath.prob_win_world_cup)} />
                <Mini label="Reach final" value={pct1(selectedPath.prob_reach_final)} />
                <Mini label="Reach semi" value={pct1(selectedPath.prob_reach_semifinal)} />
                <Mini label="Reach QF" value={pct1(selectedPath.prob_reach_quarterfinal)} />
              </div>
              {selectedPath.most_likely_path.map((stage) => (
                <div key={stage.stage} className="rounded-xl border border-white/10 bg-white/[0.045] p-3 text-sm">
                  <div className="font-bold text-cupGold">{stage.stage}</div>
                  {"opponents" in stage ? (
                    <div className="text-white/60">Opponents: {stage.opponents?.join(", ")} · xPts {stage.expected_points?.toFixed(2)}</div>
                  ) : (
                    <div className="text-white/60">
                      Likely opponent: {stage.most_likely_opponent} · face {pct1(stage.probability_of_facing_opponent ?? 0)} · advance {pct1(stage.prob_win_stage ?? 0)}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : null}
        </div>
      </div>

      <div className="grid gap-5 md:grid-cols-2">
        <List title="Dark horse teams" rows={darkHorses} />
        <List title="Most volatile teams" rows={volatile} />
      </div>
    </div>
  );
}

function Tile({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="glass rounded-2xl p-5">
      <div className="text-xs uppercase tracking-[0.18em] text-white/44">{label}</div>
      <div className="mt-2 text-2xl font-black">{value}</div>
      {detail ? <div className="mt-2 text-sm text-cupGold">{detail}</div> : null}
    </div>
  );
}

function Mini({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
      <div className="text-xs text-white/42">{label}</div>
      <div className="text-lg font-black">{value}</div>
    </div>
  );
}

function List({ title, rows }: { title: string; rows: Array<{ country: string; prob_win_world_cup: number; prob_reach_round_of_32: number }> }) {
  return (
    <div className="glass rounded-2xl p-5">
      <h3 className="mb-3 text-lg font-black">{title}</h3>
      <div className="space-y-2">
        {rows.map((row) => (
          <div key={row.country} className="flex justify-between rounded-xl border border-white/10 bg-white/[0.045] p-3 text-sm">
            <span>{row.country}</span>
            <span className="text-cupGold">{pct1(row.prob_win_world_cup)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
