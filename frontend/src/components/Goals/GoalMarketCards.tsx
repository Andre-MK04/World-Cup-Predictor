import { pct1 } from "../../lib/metrics";

type Props = {
  over25?: number;
  under25?: number;
  btts?: number;
};

export function GoalMarketCards({ over25 = 0, under25 = 0, btts = 0 }: Props) {
  const rows = [
    { label: "Over 2.5", value: over25, tone: "text-cupGreen" },
    { label: "Under 2.5", value: under25, tone: "text-cupGold" },
    { label: "Both score", value: btts, tone: "text-cupBlue" },
  ];
  return (
    <div className="grid gap-2">
      {rows.map((row) => (
        <div key={row.label} className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
          <div className="text-xs uppercase tracking-[0.16em] text-white/42">{row.label}</div>
          <div className={`mt-1 text-2xl font-black ${row.tone}`}>{pct1(row.value)}</div>
        </div>
      ))}
    </div>
  );
}
