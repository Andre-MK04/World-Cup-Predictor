import type { DashboardData } from "../App";

export function Data({ data }: { data: DashboardData }) {
  const datasets = [
    { name: "Predictions", rows: data.predictions.length, path: "outputs/predictions.csv" },
    { name: "Teams", rows: data.teams.length, path: "data/raw/teams_2026.csv" },
    { name: "Knockout slots", rows: data.knockout.length, path: "data/raw/knockout_schedule_2026.csv" },
    { name: "Warnings", rows: data.warnings.length, path: "outputs/prediction_warnings.json" },
    { name: "Data quality warnings", rows: data.dataQuality.warnings.length, path: "outputs/data_quality_report.json" },
  ];

  return (
    <div className="space-y-5">
      <div className="glass rounded-2xl p-5">
        <h2 className="text-2xl font-black">Data quality board</h2>
        <p className="mt-2 text-sm text-white/58">
          Player, lineup, injury, weather, and live-condition files are intentionally empty or sparse until verified sources are added.
        </p>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {datasets.map((dataset) => (
          <div key={dataset.name} className="glass rounded-2xl p-5">
            <div className="text-xs uppercase tracking-[0.18em] text-white/40">{dataset.name}</div>
            <div className="mt-2 text-3xl font-black">{dataset.rows}</div>
            <div className="mt-2 text-sm text-white/50">{dataset.path}</div>
          </div>
        ))}
      </div>
      <div className="glass rounded-2xl p-5">
        <h3 className="mb-3 text-lg font-bold">Data quality warnings</h3>
        <div className="space-y-2">
          {data.dataQuality.warnings.map((warning) => (
            <div key={warning} className="rounded-xl border border-cupGold/30 bg-cupGold/10 p-3 text-sm text-cupGold">{warning}</div>
          ))}
        </div>
      </div>
      <div className="glass rounded-2xl p-5">
        <h3 className="mb-3 text-lg font-bold">Missing data counts</h3>
        <div className="grid gap-2 md:grid-cols-2">
          {Object.entries(data.dataQuality.missing).map(([key, value]) => (
            <div key={key} className="flex justify-between rounded-xl border border-white/10 bg-white/[0.045] p-3 text-sm">
              <span>{key}</span>
              <span className="text-cupGold">{value.length}</span>
            </div>
          ))}
        </div>
      </div>
      <div className="glass rounded-2xl p-5">
        <h3 className="mb-3 text-lg font-bold">Team name mapping examples</h3>
        <div className="grid gap-2 text-sm md:grid-cols-2">
          {[
            "USA -> United States",
            "Korea Republic -> South Korea",
            "IR Iran -> Iran",
            "Türkiye/Turkiye -> Turkey",
            "Ivory Coast -> Cote d'Ivoire",
            "Curaçao -> Curacao",
            "DR Congo -> Congo DR",
          ].map((row) => (
            <div key={row} className="rounded-xl border border-white/10 bg-white/[0.045] p-3">{row}</div>
          ))}
        </div>
      </div>
    </div>
  );
}
