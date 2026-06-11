import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CheckCircle2, Info, XCircle } from "lucide-react";
import type { DashboardData } from "../App";
import type { BacktestPrediction } from "../lib/types";
import { confidenceTone, pct, pct1, teamColor } from "../lib/metrics";
import { ProbabilityBar } from "../components/Matches/ProbabilityBar";

const outcomeLabels: Record<string, string> = {
  team_a_win: "Country A win",
  draw: "Draw",
  team_b_win: "Country B win",
};

const resultColors: Record<string, string> = {
  team_a_win: "#00a86b",
  draw: "#ffd166",
  team_b_win: "#2f7cff",
};

export function Simulation2022({ data }: { data: DashboardData }) {
  const { predictions, metrics, groups } = data.backtest2022;
  const [selectedGroup, setSelectedGroup] = useState("All");
  const openingMatches = predictions.filter((match) => match.opening_fixture);
  const filteredGroups = selectedGroup === "All" ? groups : groups.filter((row) => row.group === selectedGroup);
  const groupOptions = ["All", ...Array.from(new Set(groups.map((row) => row.group))).sort()];

  const distribution = useMemo(() => {
    return ["team_a_win", "draw", "team_b_win"].map((key) => ({
      result: outcomeLabels[key],
      actual: _share(predictions, "actual_result", key),
      predicted: _share(predictions, "predicted_result", key),
      fill: resultColors[key],
    }));
  }, [predictions]);

  const strongestCalls = useMemo(
    () => [...predictions].sort((a, b) => b.confidence - a.confidence).slice(0, 6),
    [predictions],
  );

  return (
    <div className="space-y-5">
      <section className="glow-border glass overflow-hidden rounded-2xl p-6">
        <div className="grid gap-5 xl:grid-cols-[1fr_360px]">
          <div>
            <div className="text-xs uppercase tracking-[0.22em] text-cupGold">Qatar 2022 backtest</div>
            <h1 className="mt-2 max-w-4xl text-4xl font-black leading-tight md:text-5xl">
              How today&apos;s model would have seen the 2022 group stage
            </h1>
            <p className="mt-4 max-w-3xl text-sm leading-6 text-white/62">
              Predictions use only matches before {metrics.cutoff_date}. The actual 2022 scores are joined afterward to measure accuracy,
              calibration, and simulated group qualification performance.
            </p>
          </div>
          <div className="rounded-2xl border border-white/10 bg-white/[0.055] p-4">
            <div className="flex items-start gap-3">
              <Info className="mt-1 shrink-0 text-cupGold" size={20} />
              <div>
                <div className="font-bold">Backtest mode</div>
                <p className="mt-1 text-sm leading-5 text-white/58">{metrics.model_note}</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
        <MetricTile label="Full group accuracy" value={pct1(metrics.accuracy)} detail={`${metrics.matches_evaluated} matches`} />
        <MetricTile label="Opening accuracy" value={pct1(metrics.opening_fixture_metrics.accuracy)} detail={`${metrics.opening_fixtures_evaluated} opening fixtures`} />
        <MetricTile label="Top-2 accuracy" value={pct1(metrics.top_2_accuracy)} detail="Actual result in top two outcomes" />
        <MetricTile label="Log loss" value={metrics.log_loss.toFixed(3)} detail="Lower is better" />
        <MetricTile label="Qualification call" value={pct1(metrics.group_stage_simulation.qualification_projection_accuracy)} detail={`${metrics.group_stage_simulation.simulations.toLocaleString()} simulations`} />
      </section>

      <section className="grid gap-5 xl:grid-cols-[1fr_430px]">
        <div className="glass rounded-2xl p-5">
          <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
            <div>
              <h2 className="text-2xl font-black">Opening fixtures</h2>
              <p className="text-sm text-white/50">First match for every 2022 group, scored against the real result.</p>
            </div>
            <div className="rounded-full border border-white/12 bg-white/8 px-3 py-1 text-sm text-white/70">
              {openingMatches.filter((match) => match.correct).length} / {openingMatches.length} correct
            </div>
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            {openingMatches.map((match) => (
              <BacktestMatchCard key={match.match_id} match={match} teams={data.teams} />
            ))}
          </div>
        </div>

        <div className="space-y-5">
          <div className="glass rounded-2xl p-5">
            <h2 className="mb-4 text-xl font-black">Outcome distribution</h2>
            <div className="h-[270px]">
              <ResponsiveContainer>
                <BarChart data={distribution}>
                  <CartesianGrid stroke="rgba(255,255,255,.08)" vertical={false} />
                  <XAxis dataKey="result" stroke="rgba(255,255,255,.55)" tick={{ fontSize: 12 }} />
                  <YAxis tickFormatter={(value) => `${Math.round(Number(value) * 100)}%`} stroke="rgba(255,255,255,.55)" />
                  <Tooltip formatter={(value: number) => pct1(value)} contentStyle={{ background: "#101827", border: "1px solid rgba(255,255,255,.16)" }} />
                  <Legend />
                  <Bar dataKey="actual" name="Actual" radius={[8, 8, 0, 0]}>
                    {distribution.map((row) => <Cell key={`actual-${row.result}`} fill={row.fill} />)}
                  </Bar>
                  <Bar dataKey="predicted" name="Predicted" fill="#ffffff" fillOpacity={0.42} radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass rounded-2xl p-5">
            <h2 className="mb-4 text-xl font-black">Strongest calls</h2>
            <div className="space-y-2">
              {strongestCalls.map((match) => (
                <div key={match.match_id} className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.045] p-3 text-sm">
                  <div>
                    <div className="font-bold">{match.team_a} vs {match.team_b}</div>
                    <div className="text-white/48">Predicted {match.predicted_winner_country} · actual {_actualLabel(match)}</div>
                  </div>
                  <div className={match.correct ? "text-cupGreen" : "text-cupRed"}>{pct(match.confidence)}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="glass rounded-2xl p-5">
        <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
          <div>
            <h2 className="text-2xl font-black">Simulated group qualification</h2>
            <p className="text-sm text-white/50">Projected probability to reach the Round of 16 compared with the actual 2022 group table.</p>
          </div>
          <select
            value={selectedGroup}
            onChange={(event) => setSelectedGroup(event.target.value)}
            className="rounded-xl border border-white/10 bg-white/8 px-4 py-3 text-white outline-none"
          >
            {groupOptions.map((group) => (
              <option key={group}>{group}</option>
            ))}
          </select>
        </div>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {filteredGroups.map((row) => (
            <motion.div
              key={`${row.group}-${row.country}`}
              whileHover={{ y: -3 }}
              className={`rounded-2xl border p-4 ${
                row.qualified_projection_correct ? "border-cupGreen/35 bg-cupGreen/10" : "border-cupRed/35 bg-cupRed/10"
              }`}
            >
              <div className="mb-3 flex items-start justify-between gap-3">
                <div>
                  <div className="text-xs uppercase tracking-[0.16em] text-white/42">Group {row.group}</div>
                  <div className="mt-1 text-xl font-black">{row.country}</div>
                </div>
                {row.qualified_projection_correct ? <CheckCircle2 className="text-cupGreen" /> : <XCircle className="text-cupRed" />}
              </div>
              <ProbabilityBar
                label="Projected qualify"
                probability={row.prob_qualify_round_of_16}
                color={row.qualified_projection_correct ? "#00a86b" : "#ff3158"}
                highlighted
              />
              <div className="mt-4 grid grid-cols-2 gap-2 text-sm">
                <Mini label="Win group" value={pct1(row.prob_win_group)} />
                <Mini label="Sim xPts" value={row.avg_group_points_simulated.toFixed(2)} />
                <Mini label="Actual pts" value={String(row.actual_group_points)} />
                <Mini label="Actual rank" value={`#${row.actual_group_rank}`} />
              </div>
            </motion.div>
          ))}
        </div>
      </section>

      <section className="glass rounded-2xl p-5">
        <h2 className="mb-3 text-xl font-black">Backtest limitations</h2>
        <div className="grid gap-3 md:grid-cols-3">
          {(metrics.data_limitations ?? []).map((item) => (
            <div key={item} className="rounded-xl border border-white/10 bg-white/[0.045] p-4 text-sm leading-6 text-white/62">
              {item}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

function BacktestMatchCard({ match, teams }: { match: BacktestPrediction; teams: DashboardData["teams"] }) {
  const entries = [
    { label: match.team_a, probability: match.p_team_a_win, color: teamColor(teams, match.team_a, "#00a86b") },
    { label: "Draw", probability: match.p_draw, color: "#ffd166" },
    { label: match.team_b, probability: match.p_team_b_win, color: teamColor(teams, match.team_b, "#2f7cff") },
  ];
  const top = Math.max(...entries.map((entry) => entry.probability));

  return (
    <motion.article whileHover={{ y: -4 }} className="rounded-2xl border border-white/10 bg-white/[0.045] p-4">
      <div className="mb-4 flex items-start justify-between gap-3">
        <div>
          <h3 className="text-xl font-black">
            {match.team_a} <span className="text-white/35">vs</span> {match.team_b}
          </h3>
          <p className="mt-1 text-xs text-white/48">
            {match.date} / Group {match.group} / {match.stadium}
          </p>
        </div>
        <div className={`rounded-full border px-3 py-1 text-xs ${match.correct ? "border-cupGreen/40 bg-cupGreen/12 text-cupGreen" : "border-cupRed/40 bg-cupRed/12 text-cupRed"}`}>
          {match.correct ? "Correct" : "Missed"}
        </div>
      </div>

      <div className="space-y-3">
        {entries.map((entry) => (
          <ProbabilityBar
            key={entry.label}
            label={entry.label}
            probability={entry.probability}
            color={entry.color}
            highlighted={entry.probability === top}
          />
        ))}
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-white/10 bg-black/15 p-3 text-sm">
        <div>
          <div className="text-xs uppercase tracking-[0.14em] text-white/38">Predicted</div>
          <div className="mt-1 font-black">{match.predicted_winner_country}</div>
          <div className="text-white/48">{confidenceTone(match.confidence)} · {pct(match.confidence)}</div>
        </div>
        <div>
          <div className="text-xs uppercase tracking-[0.14em] text-white/38">Actual</div>
          <div className="mt-1 font-black">{match.actual_team_a_score}-{match.actual_team_b_score}</div>
          <div className="text-white/48">{_actualLabel(match)}</div>
        </div>
      </div>
    </motion.article>
  );
}

function MetricTile({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="glass rounded-2xl p-5">
      <div className="text-xs uppercase tracking-[0.18em] text-white/44">{label}</div>
      <div className="mt-2 text-3xl font-black">{value}</div>
      <div className="mt-2 text-sm text-white/54">{detail}</div>
    </div>
  );
}

function Mini({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/10 bg-black/15 p-3">
      <div className="text-xs text-white/42">{label}</div>
      <div className="mt-1 font-black">{value}</div>
    </div>
  );
}

function _share(matches: BacktestPrediction[], column: "actual_result" | "predicted_result", value: string) {
  if (!matches.length) return 0;
  return matches.filter((match) => match[column] === value).length / matches.length;
}

function _actualLabel(match: BacktestPrediction) {
  if (match.actual_result === "draw") return "Draw";
  if (match.actual_result === "team_a_win") return match.team_a;
  return match.team_b;
}
