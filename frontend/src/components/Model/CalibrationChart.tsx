import { Line, LineChart, ResponsiveContainer, Scatter, XAxis, YAxis, Tooltip, CartesianGrid } from "recharts";
import type { ModelMetrics } from "../../lib/types";

export function CalibrationChart({ metrics }: { metrics: ModelMetrics }) {
  const curve = metrics.calibration?.curve ?? [];
  const perfect = [
    { mean_confidence: 0, empirical_accuracy: 0 },
    { mean_confidence: 1, empirical_accuracy: 1 },
  ];
  return (
    <div className="glass rounded-2xl p-5">
      <h3 className="mb-4 text-lg font-bold">Calibration</h3>
      <div className="h-72">
        <ResponsiveContainer>
          <LineChart>
            <CartesianGrid stroke="rgba(255,255,255,.08)" />
            <XAxis type="number" dataKey="mean_confidence" domain={[0, 1]} stroke="rgba(255,255,255,.55)" />
            <YAxis type="number" dataKey="empirical_accuracy" domain={[0, 1]} stroke="rgba(255,255,255,.55)" />
            <Tooltip contentStyle={{ background: "#101827", border: "1px solid rgba(255,255,255,.16)" }} />
            <Line data={perfect} dataKey="empirical_accuracy" stroke="#ffd166" dot={false} />
            <Scatter data={curve} dataKey="empirical_accuracy" fill="#2f7cff" />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
