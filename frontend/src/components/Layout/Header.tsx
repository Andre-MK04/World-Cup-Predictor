import { motion } from "framer-motion";

export function Header() {
  return (
    <motion.header
      initial={{ opacity: 0, y: -12 }}
      animate={{ opacity: 1, y: 0 }}
      className="glow-border glass mb-5 overflow-hidden rounded-2xl p-6 md:p-8"
    >
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.24em] text-cupGold">
            Canada - Mexico - United States 2026
          </p>
          <h1 className="text-4xl font-black leading-none md:text-6xl">World Cup Predictor</h1>
          <p className="mt-3 max-w-2xl text-sm text-white/68">
            Calibrated match probabilities, country-first forecasts, and model transparency. No result is shown as guaranteed.
          </p>
        </div>
        <div className="rounded-full border border-cupGold/40 bg-cupGold/10 px-4 py-2 text-sm text-cupGold shadow-glow">
          Probabilistic model
        </div>
      </div>
    </motion.header>
  );
}
