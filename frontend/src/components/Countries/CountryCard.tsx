import type { Team } from "../../lib/types";
import { pct1 } from "../../lib/metrics";

type Props = {
  country: string;
  group: string;
  expectedPoints: number;
  avgWin: number;
  avgStrength: number;
  team?: Team;
};

export function CountryCard({ country, group, expectedPoints, avgWin, avgStrength, team }: Props) {
  return (
    <div className="glass rounded-2xl border-l-4 p-4" style={{ borderLeftColor: team?.primary_color ?? "#2f7cff" }}>
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-xl font-black">{country}</h3>
          <p className="text-sm text-white/50">Group {group}</p>
        </div>
        <div className="rounded-full bg-white/10 px-3 py-1 text-xs text-white/60">{team?.confederation ?? "WC"}</div>
      </div>
      <div className="mt-4 grid grid-cols-3 gap-3 text-sm">
        <div>
          <div className="text-white/40">Exp pts</div>
          <div className="font-black text-cupGold">{expectedPoints.toFixed(2)}</div>
        </div>
        <div>
          <div className="text-white/40">Avg win</div>
          <div className="font-black">{pct1(avgWin)}</div>
        </div>
        <div>
          <div className="text-white/40">Strength</div>
          <div className="font-black">{pct1(avgStrength)}</div>
        </div>
      </div>
    </div>
  );
}
