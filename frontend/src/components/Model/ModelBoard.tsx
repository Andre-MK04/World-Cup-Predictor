import type { ModelMetrics, Warning } from "../../lib/types";
import { pct1 } from "../../lib/metrics";
import { CalibrationChart } from "./CalibrationChart";
import { FeatureImportance } from "./FeatureImportance";

export function ModelBoard({ metrics, warnings }: { metrics: ModelMetrics; warnings: Warning[] }) {
  return (
    <div className="space-y-5">
      <div className="grid gap-4 md:grid-cols-3">
        <Metric label="Model" value="Calibrated logistic" detail={metrics.calibration?.status ?? "Calibration status unknown"} />
        <Metric label="Log loss" value={metrics.log_loss?.toFixed(3) ?? "n/a"} />
        <Metric label="Accuracy" value={metrics.accuracy !== undefined ? pct1(metrics.accuracy) : "n/a"} />
      </div>
      <div className="grid gap-5 xl:grid-cols-2">
        <CalibrationChart metrics={metrics} />
        <FeatureImportance />
      </div>
      <div className="glass rounded-2xl p-5">
        <h3 className="mb-3 text-lg font-bold">Model limitations</h3>
        <p className="text-sm leading-6 text-white/65">
          This model is probabilistic, not deterministic. A 55% favorite still fails often in football. Current demo data is small, so
          calibration and a football prior are used to prevent impossible certainty. Better historical results, verified Elo snapshots,
          player availability, and live conditions should improve the forecasts.
        </p>
        <div className="mt-4 space-y-2">
          {warnings.length === 0 ? (
            <div className="rounded-xl border border-cupGreen/30 bg-cupGreen/10 p-3 text-sm text-cupGreen">No probability sanity warnings.</div>
          ) : (
            warnings.map((warning, index) => (
              <div key={index} className="rounded-xl border border-cupGold/30 bg-cupGold/10 p-3 text-sm text-cupGold">
                {warning.message}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

function Metric({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="glass rounded-2xl p-5">
      <div className="text-xs uppercase tracking-[0.18em] text-white/44">{label}</div>
      <div className="mt-2 text-2xl font-black">{value}</div>
      {detail ? <div className="mt-2 text-xs text-white/48">{detail}</div> : null}
    </div>
  );
}
