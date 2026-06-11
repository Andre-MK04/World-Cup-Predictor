export function MatchExplanation({ text }: { text: string }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.045] p-3 text-sm leading-6 text-white/68">
      <span className="font-semibold text-cupGold">Model note: </span>
      {text}
    </div>
  );
}
