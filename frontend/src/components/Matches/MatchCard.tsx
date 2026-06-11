import { motion } from "framer-motion";
import type { Prediction, Team } from "../../lib/types";
import { confidenceTone, pct1, teamColor } from "../../lib/metrics";
import { ProbabilityBar } from "./ProbabilityBar";
import { MatchExplanation } from "./MatchExplanation";
import { ExpectedGoalsComparison } from "../Goals/ExpectedGoalsComparison";
import { TopScorelinesChart } from "../Goals/TopScorelinesChart";
import { GoalMarketCards } from "../Goals/GoalMarketCards";
import { DrawProbabilityIndicator } from "../Goals/DrawProbabilityIndicator";
import { ScorelineWarningBadge } from "../Goals/ScorelineWarningBadge";

type Props = {
  match: Prediction;
  teams: Team[];
};

export function MatchCard({ match, teams }: Props) {
  const entries = [
    { label: match.team_a, probability: match.p_team_a_win, color: teamColor(teams, match.team_a, "#00a86b") },
    { label: "Draw", probability: match.p_draw, color: "#ffd166" },
    { label: match.team_b, probability: match.p_team_b_win, color: teamColor(teams, match.team_b, "#2f7cff") },
  ];
  const top = Math.max(...entries.map((entry) => entry.probability));
  const singleScoreline = match.most_likely_single_scoreline ?? match.most_likely_score;
  const singleScorelineProbability =
    match.most_likely_scoreline_probability ??
    match.top_5_scorelines?.find((row) => row.score === singleScoreline)?.probability;
  const showGoalTotalNote =
    (match.over_2_5_probability ?? 0) > 0.5 && scorelineGoalTotal(singleScoreline) <= 2;

  return (
    <motion.article whileHover={{ y: -4 }} className="glow-border glass rounded-2xl p-5">
      <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
        <div>
          <h3 className="text-2xl font-black">
            {match.team_a} <span className="text-white/35">vs</span> {match.team_b}
          </h3>
          <p className="mt-1 text-sm text-white/50">
            {match.date} / Group {match.group} / {match.stadium || match.city}
          </p>
        </div>
        <div className="rounded-full border border-white/12 bg-white/8 px-3 py-1 text-sm text-white/72">
          {confidenceTone(match.confidence)}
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
      {match.expected_goals_team_a !== undefined && match.expected_goals_team_b !== undefined ? (
        <div className="mt-4 grid gap-3 xl:grid-cols-[1fr_240px]">
          <div className="space-y-3">
            <ExpectedGoalsComparison
              teamA={match.team_a}
              teamB={match.team_b}
              expectedA={match.expected_goals_team_a_adjusted ?? match.expected_goals_team_a}
              expectedB={match.expected_goals_team_b_adjusted ?? match.expected_goals_team_b}
              total={match.expected_total_goals}
            />
            <TopScorelinesChart scorelines={match.top_5_scorelines} />
            <ScorelineWarningBadge warnings={match.scoreline_model_warnings} />
          </div>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-1">
            <div className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
              <div className="text-xs uppercase tracking-[0.16em] text-white/42">Most likely single scoreline</div>
              <div className="mt-1 text-3xl font-black text-cupGold">{singleScoreline}</div>
              {singleScorelineProbability !== undefined ? (
                <div className="mt-1 text-sm font-bold text-white/70">{pct1(singleScorelineProbability)}</div>
              ) : null}
              <div className="mt-1 text-xs leading-5 text-white/50">
                Single scorelines usually remain low probability.
              </div>
            </div>
            <DrawProbabilityIndicator probability={match.p_draw_poisson} />
            <GoalMarketCards
              over25={match.over_2_5_probability}
              under25={match.under_2_5_probability}
              btts={match.both_teams_to_score_probability}
            />
          </div>
        </div>
      ) : null}
      {showGoalTotalNote ? (
        <div className="mt-3 rounded-xl border border-cupBlue/20 bg-cupBlue/10 p-3 text-xs leading-5 text-white/62">
          Although the top single scoreline is low-scoring, the combined probability of all 3+ goal outcomes is higher.
        </div>
      ) : null}
      <div className="mt-4 grid gap-3 md:grid-cols-[1fr_auto] md:items-center">
        <div>
          <div className="text-xs uppercase tracking-[0.18em] text-white/40">Predicted</div>
          <div className="text-lg font-black">{match.predicted_winner_country}</div>
        </div>
        <div className="text-left md:text-right">
          <div className="text-xs uppercase tracking-[0.18em] text-white/40">Confidence</div>
          <div className="text-lg font-black">{Math.round(match.predicted_winner_probability * 100)}%</div>
        </div>
      </div>
      <div className="mt-4">
        <MatchExplanation text={match.model_explanation} />
      </div>
    </motion.article>
  );
}

function scorelineGoalTotal(scoreline?: string) {
  if (!scoreline) return 0;
  const [a, b] = scoreline.split("-").map((value) => Number(value));
  return Number.isFinite(a) && Number.isFinite(b) ? a + b : 0;
}
