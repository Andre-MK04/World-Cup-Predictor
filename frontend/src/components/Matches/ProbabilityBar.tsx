import { motion } from "framer-motion";
import { pct } from "../../lib/metrics";

type Props = {
  label: string;
  probability: number;
  color: string;
  highlighted?: boolean;
};

export function ProbabilityBar({ label, probability, color, highlighted }: Props) {
  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-sm">
        <span className={highlighted ? "font-bold text-white" : "text-white/72"}>{label}</span>
        <span className="font-bold">{pct(probability)}</span>
      </div>
      <div className="h-3 overflow-hidden rounded-full bg-white/10">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${probability * 100}%` }}
          transition={{ duration: 0.75, ease: "easeOut" }}
          className="h-full rounded-full"
          style={{ background: color, boxShadow: highlighted ? `0 0 18px ${color}` : undefined }}
        />
      </div>
    </div>
  );
}
