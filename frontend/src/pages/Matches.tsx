import { useMemo, useState } from "react";
import type { DashboardData } from "../App";
import { MatchList } from "../components/Matches/MatchList";

export function Matches({ data }: { data: DashboardData }) {
  const [query, setQuery] = useState("");
  const [group, setGroup] = useState("All");
  const [level, setLevel] = useState("All");

  const groups = ["All", ...Array.from(new Set(data.predictions.map((match) => match.group ?? "").filter(Boolean))).sort()];
  const levels = ["All", "Very uncertain", "Moderate", "Strong", "Very strong"];

  const filtered = useMemo(() => {
    return data.predictions.filter((match) => {
      const haystack = `${match.team_a} ${match.team_b} ${match.stadium} ${match.city}`.toLowerCase();
      const matchesQuery = haystack.includes(query.toLowerCase());
      const matchesGroup = group === "All" || match.group === group;
      const matchesLevel = level === "All" || match.confidence_label === level;
      return matchesQuery && matchesGroup && matchesLevel;
    });
  }, [data.predictions, group, level, query]);

  return (
    <div className="space-y-5">
      <div className="glass rounded-2xl p-4">
        <div className="grid gap-3 md:grid-cols-[1fr_180px_200px]">
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search country, venue, city"
            className="rounded-xl border border-white/10 bg-white/8 px-4 py-3 text-white outline-none placeholder:text-white/35"
          />
          <select value={group} onChange={(event) => setGroup(event.target.value)} className="rounded-xl border border-white/10 bg-white/8 px-4 py-3 text-white outline-none">
            {groups.map((item) => (
              <option key={item}>{item}</option>
            ))}
          </select>
          <select value={level} onChange={(event) => setLevel(event.target.value)} className="rounded-xl border border-white/10 bg-white/8 px-4 py-3 text-white outline-none">
            {levels.map((item) => (
              <option key={item}>{item}</option>
            ))}
          </select>
        </div>
      </div>
      <MatchList matches={filtered} teams={data.teams} />
    </div>
  );
}
