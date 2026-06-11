import { pct1 } from "../../lib/metrics";

export function DrawProbabilityIndicator({ probability = 0 }: { probability?: number }) {
  const tone = probability >= 0.24 ? "text-cupGold" : probability >= 0.18 ? "text-white" : "text-cupRed";
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
      <div className="text-xs uppercase tracking-[0.16em] text-white/42">Scoreline draw signal</div>
      <div className={`mt-1 text-2xl font-black ${tone}`}>{pct1(probability)}</div>
      <div className="mt-2 h-2 overflow-hidden rounded-full bg-white/10">
        <div className="h-full rounded-full bg-cupGold" style={{ width: `${Math.min(probability * 100, 100)}%` }} />
      </div>
    </div>
  );
}
