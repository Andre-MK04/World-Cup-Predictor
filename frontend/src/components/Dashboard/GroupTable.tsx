import { groupTables, pct1 } from "../../lib/metrics";
import type { Prediction } from "../../lib/types";

export function GroupTable({ predictions }: { predictions: Prediction[] }) {
  const groups = groupTables(predictions);
  return (
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
      {groups.map((group) => (
        <div key={group.group} className="glass rounded-2xl p-4">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="font-black">Group {group.group}</h3>
            <span className="text-xs text-white/45">Projected</span>
          </div>
          <div className="space-y-2">
            {group.rows.map((row, index) => (
              <div key={row.country} className="grid grid-cols-[24px_1fr_64px_58px] items-center gap-2 text-sm">
                <span className="text-white/45">{index + 1}</span>
                <span className="font-semibold">{row.country}</span>
                <span className="text-right text-cupGold">{row.expectedPoints.toFixed(2)}</span>
                <span className="text-right text-white/50">{pct1(row.avgWin)}</span>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
