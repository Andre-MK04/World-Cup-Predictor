import type { DashboardData } from "../App";
import { BracketView } from "../components/Bracket/BracketView";

export function Bracket({ data }: { data: DashboardData }) {
  return (
    <div className="space-y-5">
      <div className="glass rounded-2xl p-5">
        <h2 className="text-2xl font-black">Knockout bracket</h2>
        <p className="mt-2 text-sm text-white/58">
          These are official slot placeholders. Country-specific knockout predictions require the tournament simulator.
        </p>
      </div>
      <BracketView matches={data.knockout} />
    </div>
  );
}
