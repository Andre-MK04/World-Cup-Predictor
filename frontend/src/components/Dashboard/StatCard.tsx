import { motion } from "framer-motion";

type Props = {
  label: string;
  value: string;
  detail?: string;
};

export function StatCard({ label, value, detail }: Props) {
  return (
    <motion.div whileHover={{ y: -3 }} className="glass rounded-2xl p-5">
      <div className="text-xs uppercase tracking-[0.18em] text-white/44">{label}</div>
      <div className="mt-2 text-3xl font-black">{value}</div>
      {detail ? <div className="mt-2 text-sm text-white/56">{detail}</div> : null}
    </motion.div>
  );
}
