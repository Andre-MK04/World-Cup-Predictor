import { motion } from "framer-motion";

type Props = {
  teamA: string;
  teamB: string;
  expectedA?: number;
  expectedB?: number;
};

export function ExpectedGoalsBar({ teamA, teamB, expectedA = 0, expectedB = 0 }: Props) {
  const total = Math.max(expectedA + expectedB, 0.1);
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.045] p-3">
      <div className="mb-2 flex items-center justify-between text-xs uppercase tracking-[0.16em] text-white/42">
        <span>Expected goals</span>
        <span>{(expectedA + expectedB).toFixed(2)} total</span>
      </div>
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-3 text-sm">
        <div>
          <div className="font-bold">{teamA}</div>
          <div className="text-cupGreen">{expectedA.toFixed(2)}</div>
        </div>
        <div className="h-3 w-32 overflow-hidden rounded-full bg-white/10 md:w-44">
          <motion.div
            initial={{ width: 0 }}
            animate={{ width: `${(expectedA / total) * 100}%` }}
            transition={{ duration: 0.7, ease: "easeOut" }}
            className="h-full rounded-full bg-cupGreen shadow-glow"
          />
        </div>
        <div className="text-right">
          <div className="font-bold">{teamB}</div>
          <div className="text-cupBlue">{expectedB.toFixed(2)}</div>
        </div>
      </div>
    </div>
  );
}
