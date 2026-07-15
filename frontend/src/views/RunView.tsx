import type { MetricRecord, RunEvent, RunRecord, SampleRequest } from "../types";
import { RunDetail } from "../components/RunDetail";

export function RunView({
  run,
  events,
  metrics,
  onStop,
  onSample,
  onCheckpoint,
  onResume,
  busy,
  mode,
}: {
  run: RunRecord | null;
  events: RunEvent[];
  metrics: MetricRecord[];
  onStop: () => void;
  onSample: (request: SampleRequest) => void;
  onCheckpoint: () => void;
  onResume: () => void;
  busy: {
    stopping: boolean;
    sampling: boolean;
    checkpointing: boolean;
    resuming: boolean;
  };
  mode?: "summary" | "artifacts";
}) {
  return (
    <RunDetail
      run={run}
      events={events}
      metrics={metrics}
      onStop={onStop}
      onSample={onSample}
      onCheckpoint={onCheckpoint}
      onResume={onResume}
      busy={busy}
      mode={mode}
    />
  );
}
