import { ExpectedGoalsBar } from "./ExpectedGoalsBar";

type Props = {
  teamA: string;
  teamB: string;
  expectedA?: number;
  expectedB?: number;
  total?: number;
};

export function ExpectedGoalsComparison({ teamA, teamB, expectedA = 0, expectedB = 0, total }: Props) {
  return (
    <div className="space-y-2">
      <ExpectedGoalsBar teamA={teamA} teamB={teamB} expectedA={expectedA} expectedB={expectedB} />
      <div className="rounded-xl border border-white/10 bg-white/[0.035] px-3 py-2 text-xs leading-5 text-white/56">
        Expected goals are scoring rates, not exact predicted goals. Expected total:{" "}
        <span className="font-bold text-white">{(total ?? expectedA + expectedB).toFixed(2)}</span>.
      </div>
    </div>
  );
}
