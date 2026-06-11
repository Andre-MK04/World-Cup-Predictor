import { TopScorelines } from "./TopScorelines";

type Scoreline = {
  score: string;
  probability: number;
};

export function TopScorelinesChart({ scorelines = [] }: { scorelines?: Scoreline[] }) {
  return <TopScorelines scorelines={scorelines} />;
}
