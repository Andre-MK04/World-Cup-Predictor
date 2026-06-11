import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { pct1 } from "../../lib/metrics";

type Props = {
  over25?: number;
  btts?: number;
};

export function GoalProbabilityChart({ over25 = 0, btts = 0 }: Props) {
  const rows = [
    { label: "Over 2.5", probability: over25 },
    { label: "BTTS", probability: btts },
  ];
  return (
    <div className="h-32 rounded-xl border border-white/10 bg-white/[0.045] p-3">
      <ResponsiveContainer>
        <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 8, top: 4, bottom: 0 }}>
          <XAxis type="number" hide domain={[0, 1]} />
          <YAxis type="category" dataKey="label" width={62} stroke="rgba(255,255,255,.62)" tick={{ fontSize: 12 }} />
          <Tooltip formatter={(value: number) => pct1(value)} contentStyle={{ background: "#101827", border: "1px solid rgba(255,255,255,.16)" }} />
          <Bar dataKey="probability" fill="#2f7cff" radius={[0, 8, 8, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
