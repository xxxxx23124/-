import type { RunEvent, RunRecord } from "../types";
import { RunDetail } from "../components/RunDetail";

export function RunView({
  run,
  events,
  onStop,
  stopping,
  mode,
}: {
  run: RunRecord | null;
  events: RunEvent[];
  onStop: () => void;
  stopping: boolean;
  mode?: "summary" | "artifacts";
}) {
  return <RunDetail run={run} events={events} onStop={onStop} stopping={stopping} mode={mode} />;
}
