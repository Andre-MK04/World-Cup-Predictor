import { ScorelineMatrix } from "./ScorelineMatrix";

type Scoreline = {
  score: string;
  probability: number;
};

export function ScorelineHeatmap({ scorelines = [] }: { scorelines?: Scoreline[] }) {
  return <ScorelineMatrix scorelines={scorelines} />;
}
