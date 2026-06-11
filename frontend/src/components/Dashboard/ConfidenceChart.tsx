import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Prediction } from "../../lib/types";

export function ConfidenceChart({ predictions }: { predictions: Prediction[] }) {
  const byDay = Array.from(
    predictions.reduce((map, match) => {
      const day = new Date(match.date).toLocaleDateString(undefined, { month: "short", day: "numeric" });
      const rows = map.get(day) ?? [];
      rows.push(match.confidence);
      map.set(day, rows);
      return map;
    }, new Map<string, number[]>()),
  ).map(([date, values]) => ({
    date,
    matches: values.length,
    confidence: values.reduce((sum, value) => sum + value, 0) / values.length,
  }));

  return (
    <div className="glass rounded-2xl p-5">
      <h3 className="mb-4 text-lg font-bold">Match calendar</h3>
      <div className="h-72">
        <ResponsiveContainer>
          <BarChart data={byDay}>
            <CartesianGrid stroke="rgba(255,255,255,.08)" vertical={false} />
            <XAxis dataKey="date" stroke="rgba(255,255,255,.55)" fontSize={12} />
            <YAxis stroke="rgba(255,255,255,.55)" fontSize={12} />
            <Tooltip contentStyle={{ background: "#101827", border: "1px solid rgba(255,255,255,.16)" }} />
            <Bar dataKey="matches" fill="#2f7cff" radius={[8, 8, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
