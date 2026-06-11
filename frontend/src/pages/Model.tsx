import type { DashboardData } from "../App";
import { ModelBoard } from "../components/Model/ModelBoard";

export function Model({ data }: { data: DashboardData }) {
  return (
    <div className="space-y-5">
      <ModelBoard metrics={data.metrics} warnings={data.warnings} />
      <div className="glass rounded-2xl p-5">
        <h2 className="mb-4 text-xl font-black">Model comparison</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-white/45">
              <tr>
                <th className="py-2">Model</th>
                <th>Accuracy</th>
                <th>Balanced</th>
                <th>Top-2</th>
                <th>Log loss</th>
                <th>Brier</th>
                <th>Calibration</th>
              </tr>
            </thead>
            <tbody>
              {(data.metrics.model_comparison ?? []).map((row: any) => (
                <tr key={row.model_name} className="border-t border-white/10">
                  <td className="py-2 font-semibold">{row.model_name}</td>
                  <td>{(row.accuracy * 100).toFixed(1)}%</td>
                  <td>{(row.balanced_accuracy * 100).toFixed(1)}%</td>
                  <td>{(row.top_2_accuracy * 100).toFixed(1)}%</td>
                  <td>{row.log_loss.toFixed(3)}</td>
                  <td>{row.brier_score.toFixed(3)}</td>
                  <td>{row.calibration_error.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-sm text-white/55">
          Accuracy is only one lens. For probabilistic football predictions, log loss, Brier score, and calibration are more important.
        </p>
      </div>
      <div className="glass rounded-2xl p-5">
        <h2 className="mb-4 text-xl font-black">Goal model</h2>
        <div className="grid gap-3 md:grid-cols-4">
          <Metric label="Goal model" value={data.goalMetrics.goal_model} />
          <Metric label="A goals MAE" value={data.goalMetrics.mae_team_a_goals?.toFixed(3)} />
          <Metric label="B goals MAE" value={data.goalMetrics.mae_team_b_goals?.toFixed(3)} />
          <Metric label="Poisson draw avg" value={`${(data.goalMetrics.average_predicted_draw_probability * 100).toFixed(1)}%`} />
        </div>
        <div className="mt-5 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-white/45">
              <tr>
                <th className="py-2">Result model</th>
                <th>Accuracy</th>
                <th>Log loss</th>
                <th>Brier</th>
                <th>Draw recall</th>
                <th>Avg draw</th>
              </tr>
            </thead>
            <tbody>
              {(data.goalMetrics.result_model_comparison ?? []).map((row) => (
                <tr key={row.model_name} className="border-t border-white/10">
                  <td className="py-2 font-semibold">{row.model_name}</td>
                  <td>{(row.result_accuracy * 100).toFixed(1)}%</td>
                  <td>{row.result_log_loss.toFixed(3)}</td>
                  <td>{row.result_brier_score.toFixed(3)}</td>
                  <td>{(row.draw_recall * 100).toFixed(1)}%</td>
                  <td>{(row.average_draw_probability * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-sm text-white/55">
          Final predictions use the logistic-Poisson ensemble only when validation log loss improves over logistic. Current selection: {data.goalMetrics.ensemble_selection?.selected_for_final_predictions ? "ensemble" : "logistic"}.
        </p>
      </div>
    </div>
  );
}

function Metric({ label, value }: { label: string; value?: string }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.045] p-4">
      <div className="text-xs uppercase tracking-[0.16em] text-white/42">{label}</div>
      <div className="mt-2 text-lg font-black">{value ?? "n/a"}</div>
    </div>
  );
}
