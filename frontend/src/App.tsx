import { useEffect, useMemo, useState } from "react";
import { AppShell } from "./components/Layout/AppShell";
import { Overview } from "./pages/Overview";
import { Matches } from "./pages/Matches";
import { Countries } from "./pages/Countries";
import { Bracket } from "./pages/Bracket";
import { Model } from "./pages/Model";
import { Data } from "./pages/Data";
import { loadDashboardData } from "./lib/data";
import type { CountryPath, DataQualityReport, GoalModelMetrics, KnockoutMatch, ModelMetrics, Prediction, Team, TournamentSummary, Warning, WinnerProbability } from "./lib/types";
import { Tournament } from "./pages/Tournament";
import { Simulation2022 } from "./pages/Simulation2022";

export type PageKey = "Overview" | "Matches" | "Countries" | "Bracket" | "Tournament" | "2022 Simulation" | "Model" | "Data";

export type DashboardData = {
  predictions: Prediction[];
  teams: Team[];
  metrics: ModelMetrics;
  goalMetrics: GoalModelMetrics;
  knockout: KnockoutMatch[];
  warnings: Warning[];
  simulation: TournamentSummary[];
  winners: WinnerProbability[];
  paths: Record<string, CountryPath>;
  dataQuality: DataQualityReport;
  backtest2022: {
    predictions: import("./lib/types").BacktestPrediction[];
    metrics: import("./lib/types").BacktestMetrics;
    groups: import("./lib/types").BacktestGroupSimulation[];
  };
};

const pages: PageKey[] = ["Overview", "Matches", "Countries", "Bracket", "Tournament", "2022 Simulation", "Model", "Data"];

export default function App() {
  const [page, setPage] = useState<PageKey>("Overview");
  const [data, setData] = useState<DashboardData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadDashboardData().then(setData).catch((err: Error) => setError(err.message));
  }, []);

  const content = useMemo(() => {
    if (error) {
      return <div className="glass rounded-xl p-6 text-cupRed">Could not load dashboard data: {error}</div>;
    }
    if (!data) {
      return <div className="glass rounded-xl p-6">Loading prediction board...</div>;
    }
    if (page === "Overview") return <Overview data={data} />;
    if (page === "Matches") return <Matches data={data} />;
    if (page === "Countries") return <Countries data={data} />;
    if (page === "Bracket") return <Bracket data={data} />;
    if (page === "Tournament") return <Tournament data={data} />;
    if (page === "2022 Simulation") return <Simulation2022 data={data} />;
    if (page === "Model") return <Model data={data} />;
    return <Data data={data} />;
  }, [data, error, page]);

  return (
    <AppShell pages={pages} activePage={page} onPageChange={setPage}>
      {content}
    </AppShell>
  );
}
