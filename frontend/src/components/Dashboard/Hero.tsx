import { motion } from "framer-motion";
import type { Prediction } from "../../lib/types";
import { pct1 } from "../../lib/metrics";

type Props = {
  strongest?: Prediction;
  balanced?: Prediction;
};

export function Hero({ strongest, balanced }: Props) {
  return (
    <motion.section
      initial={{ opacity: 0, scale: 0.985 }}
      animate={{ opacity: 1, scale: 1 }}
      className="glow-border glass mb-5 rounded-2xl p-6"
    >
      <div className="grid gap-5 md:grid-cols-2">
        <div>
          <p className="text-xs uppercase tracking-[0.24em] text-cupGreen">Featured favorite</p>
          <h2 className="mt-2 text-2xl font-black">{strongest?.predicted_winner_country ?? "No data"}</h2>
          <p className="mt-2 text-white/60">
            {strongest
              ? `${strongest.team_a} vs ${strongest.team_b} - ${pct1(strongest.predicted_winner_probability)}`
              : "Generate predictions to show a featured match."}
          </p>
        </div>
        <div>
          <p className="text-xs uppercase tracking-[0.24em] text-cupGold">Most balanced</p>
          <h2 className="mt-2 text-2xl font-black">
            {balanced ? `${balanced.team_a} vs ${balanced.team_b}` : "No data"}
          </h2>
          <p className="mt-2 text-white/60">
            {balanced ? `Top probability ${pct1(balanced.confidence)} - ${balanced.confidence_label}` : ""}
          </p>
        </div>
      </div>
    </motion.section>
  );
}
