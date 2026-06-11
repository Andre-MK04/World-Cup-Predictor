import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import type { Prediction } from "../../lib/types";
import { pct1 } from "../../lib/metrics";

const colors = ["#00a86b", "#ffd166", "#2f7cff"];

export function OutcomeChart({ predictions }: { predictions: Prediction[] }) {
  const data = [
    { name: "Country A side wins", value: avg(predictions.map((m) => m.p_team_a_win)) },
    { name: "Draws", value: avg(predictions.map((m) => m.p_draw)) },
    { name: "Country B side wins", value: avg(predictions.map((m) => m.p_team_b_win)) },
  ];

  return (
    <div className="glass rounded-2xl p-5">
      <h3 className="mb-4 text-lg font-bold">Outcome distribution</h3>
      <div className="h-72">
        <ResponsiveContainer>
          <PieChart>
            <Pie data={data} dataKey="value" nameKey="name" innerRadius={70} outerRadius={105} paddingAngle={4}>
              {data.map((entry, index) => (
                <Cell key={entry.name} fill={colors[index]} />
              ))}
            </Pie>
            <Tooltip formatter={(value: number) => pct1(value)} />
          </PieChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function avg(values: number[]) {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
}
