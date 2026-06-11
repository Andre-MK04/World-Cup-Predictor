import { BarChart3, Brackets, Database, Flag, History, LayoutDashboard, SlidersHorizontal, Trophy } from "lucide-react";
import type { PageKey } from "../../App";

const icons: Record<PageKey, JSX.Element> = {
  Overview: <LayoutDashboard size={18} />,
  Matches: <Flag size={18} />,
  Countries: <BarChart3 size={18} />,
  Bracket: <Brackets size={18} />,
  Tournament: <Trophy size={18} />,
  "2022 Simulation": <History size={18} />,
  Model: <SlidersHorizontal size={18} />,
  Data: <Database size={18} />,
};

type Props = {
  pages: PageKey[];
  activePage: PageKey;
  onPageChange: (page: PageKey) => void;
};

export function Sidebar({ pages, activePage, onPageChange }: Props) {
  return (
    <aside className="glass sticky top-5 h-fit rounded-2xl p-4">
      <div className="mb-5 px-2">
        <div className="text-lg font-black">WC26</div>
        <div className="text-xs text-white/50">Prediction studio</div>
      </div>
      <nav className="grid gap-2">
        {pages.map((page) => (
          <button
            key={page}
            onClick={() => onPageChange(page)}
            className={`tab-button flex items-center gap-3 rounded-xl px-3 py-3 text-left text-sm transition hover:border-white/30 hover:bg-white/10 ${
              activePage === page ? "tab-button-active" : "text-white/72"
            }`}
          >
            {icons[page]}
            {page}
          </button>
        ))}
      </nav>
    </aside>
  );
}
