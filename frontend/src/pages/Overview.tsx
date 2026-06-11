import type { DashboardData } from "../App";
import { ConfidenceChart } from "../components/Dashboard/ConfidenceChart";
import { GroupTable } from "../components/Dashboard/GroupTable";
import { Hero } from "../components/Dashboard/Hero";
import { OutcomeChart } from "../components/Dashboard/OutcomeChart";
import { StatCard } from "../components/Dashboard/StatCard";
import { pct1 } from "../lib/metrics";

export function Overview({ data }: { data: DashboardData }) {
  const strongest = [...data.predictions].sort((a, b) => b.confidence - a.confidence)[0];
  const balanced = [...data.predictions].sort((a, b) => a.confidence - b.confidence)[0];
  const uncertain = data.predictions.filter((match) => match.confidence < 0.45).length;
  const averageConfidence = data.predictions.reduce((sum, match) => sum + match.confidence, 0) / data.predictions.length;

  return (
    <div className="space-y-5">
      <Hero strongest={strongest} balanced={balanced} />
      <div className="grid gap-4 md:grid-cols-4">
        <StatCard label="Matches loaded" value={String(data.predictions.length)} />
        <StatCard label="Avg confidence" value={pct1(averageConfidence)} />
        <StatCard label="High uncertainty" value={String(uncertain)} detail="Confidence below 45%" />
        <StatCard label="Strongest favorite" value={strongest?.predicted_winner_country ?? "n/a"} detail={strongest ? pct1(strongest.confidence) : ""} />
      </div>
      <div className="grid gap-5 xl:grid-cols-2">
        <OutcomeChart predictions={data.predictions} />
        <ConfidenceChart predictions={data.predictions} />
      </div>
      <section>
        <h2 className="mb-4 text-2xl font-black">Projected group tables</h2>
        <GroupTable predictions={data.predictions} />
      </section>
    </div>
  );
}
